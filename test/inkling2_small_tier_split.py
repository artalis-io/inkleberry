#!/usr/bin/env python3
"""Check split replay's context ownership without allocating a CUDA device."""

from contextlib import ExitStack
import ctypes as C
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import inkling2_small_tier_replay as tier
from inkling2_small_overlap import schedule
from inkling2_small_warm_upload import contiguous_sources, registered_upload, transfer


class SplitTest(unittest.TestCase):
    def test_lookahead_every_miss_mask(self):
        for mask in range(256):
            misses = [i for i in range(8) if mask & (1 << i)]
            for overlap in (False, True):
                pending, ready, done = [], {}, []

                def submit(i):
                    self.assertFalse(pending)
                    slot = misses.index(i) % 2
                    self.assertNotIn(slot, ready)
                    pending.append((slot, i))

                def wait():
                    slot, i = pending.pop()
                    ready[slot] = i

                def project(i):
                    if i in misses:
                        self.assertEqual(ready.pop(misses.index(i) % 2), i)
                    future = [j for j in misses if j > i]
                    self.assertEqual([j for _, j in pending], future[:1] if overlap else [])
                    done.append(i)

                schedule(misses, overlap, submit, wait, project)
                self.assertEqual(done, list(range(8)))
                self.assertFalse(pending or ready)

    def test_coalescing_preserves_payload_and_source_addresses(self):
        chunks = [b"up", b"s", b"down", b"scale"]
        with ExitStack() as cleanup:
            parts = contiguous_sources(cleanup, chunks, True)
            source = parts[0].obj
            base = C.addressof(C.c_ubyte.from_buffer(source))

            def call(op, *args):
                if op != "cuCtxSynchronize":
                    self.assertEqual(op, "cuMemcpyHtoD_v2")
                    target, address, size = args
                    self.assertEqual(address, base + target - 17)
                    copied.append(C.string_at(address, size))

            device = SimpleNamespace(activate=lambda: None, call=call)
            plan = [(device, [17, 17], [parts, parts], SimpleNamespace(drain=lambda: None))]
            for mode, count in (("pageable", 8), ("coalesced", 2)):
                copied = []
                transfer(plan, 2, mode, (0,))
                self.assertEqual(len(copied), count)
                self.assertEqual(b"".join(copied), b"".join(chunks) * 2)
        self.assertTrue(source.closed)

    def test_in_place_registration_lifetime(self):
        register, copy, release = "cuMemHostRegister_v2", "cuMemcpyHtoD_v2", "cuMemHostUnregister"
        source = bytearray(b"expert payload")
        address = C.addressof(C.c_ubyte.from_buffer(source))

        def call(op, *args):
            calls.append(op)
            if op == copy:
                self.assertEqual((args[0], args[1].value, args[2]), (17, address, len(source)))
            else:
                self.assertEqual(args[0].value, address)
                if op == register:
                    self.assertEqual((args[1].value, args[2]), (len(source), 0))
            if op == failure:
                raise RuntimeError(op)

        for failure in (register, copy, release, None):
            with self.subTest(failure=failure):
                calls = []
                if failure:
                    with self.assertRaisesRegex(RuntimeError, failure):
                        registered_upload(SimpleNamespace(call=call), 17, source)
                else:
                    registered_upload(SimpleNamespace(call=call), 17, source)
                self.assertEqual(calls, [register] if failure == register else [register, copy, release])

    def test_pinned_buffers_remain_owned_until_copy_completion(self):
        class Device:
            def __init__(self):
                self.host = {}
                self.pending = {}
                self.completed = {}
                self.stream_count = 0

            def activate(self):
                pass

            def call(self, operation, *args):
                if operation == "cuMemHostAlloc":
                    pointer, size, _ = args
                    storage = C.create_string_buffer(size)
                    pointer._obj.value = C.addressof(storage)
                    self.host[pointer._obj.value] = storage
                elif operation == "cuStreamCreate":
                    self.stream_count += 1
                    args[0]._obj.value = self.stream_count
                elif operation == "cuMemcpyHtoDAsync_v2":
                    pointer, host, size, stream = args
                    if stream.value in self.pending:
                        raise AssertionError("Reused an in-flight stream")
                    self.pending[stream.value] = (pointer, host, size)
                elif operation == "cuStreamSynchronize":
                    pointer, host, size = self.pending.pop(args[0].value)
                    self.completed[pointer] = C.string_at(host, size)
                elif operation == "cuStreamDestroy_v2":
                    if args[0].value in self.pending:
                        raise AssertionError("Destroyed an in-flight stream")
                elif operation == "cuMemFreeHost":
                    if any(host.value == args[0].value for _, host, _ in self.pending.values()):
                        raise AssertionError("Freed an in-flight source")
                    del self.host[args[0].value]
                else:
                    raise AssertionError(operation)

        a, b = Device(), Device()
        with ExitStack() as stack:
            first, second = tier.Staging(a, stack, 8), tier.Staging(b, stack, 8)
            with self.assertRaisesRegex(RuntimeError, "no payload"):
                first.submit(1)
            first.copy(1, [bytearray(b"abc"), bytearray(b"def")])
            first.copy(2, [bytearray(b"second")])
            second.copy(1, [bytearray(b"other")])
            self.assertEqual(len(a.pending), 2)
            self.assertEqual(len(b.pending), 1)
            first.copy(3, [bytearray(b"third")])
            self.assertEqual(a.completed, {1: b"abcdef"})
            self.assertEqual(b.completed, {})
            first.wait_for(2)
            self.assertEqual(a.completed[2], b"second")
            first.submit(4)
            first.submit(5)
            first.drain()
            self.assertEqual(a.completed[4], b"second")
            self.assertEqual(a.completed[5], b"third")
            with self.assertRaisesRegex(RuntimeError, "exceeds pinned slot"):
                first.copy(4, [bytearray(9)])
        self.assertEqual(a.completed[3], b"third")
        self.assertEqual(b.completed[1], b"other")
        self.assertFalse(a.host or b.host or a.pending or b.pending)

    def test_selects_owner_and_shares_ram_cache(self):
        activates, closes, installs = [], [], []

        class Device:
            def __init__(self, index):
                self.index = index

            def info(self):
                return (1 << 30, 1 << 30)

            def activate(self):
                activates.append(self.index)

            def close(self):
                closes.append(self.index)

        class VRAM(tier.VRAM):
            def insert(self, key, chunks):
                self.assert_owner(key)
                self.entries[key] = (0, sum(map(len, chunks)))
                self.checked_formats.add("nvfp4" if key[0] < 40 else "mxfp8")
                installs.append((self.device.index, key))

            def assert_owner(self, key):
                if activates[-1] != self.device.index or (key[0] >= 24) != bool(self.device.index):
                    raise AssertionError("Wrong device context for expert")

        with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
            root = Path(work)
            (root / "weights").write_bytes(b"abc")
            (root / "verified").write_text(json.dumps(dict(sha256=tier.PIN["sha256"], files={})))
            (root / "manifest.json").write_text(json.dumps(tier.PIN))
            cases = [("fixture", [("prompt", [(23, 3), (24, 4), (40, 2)]),
                                  ("continuation", [(23, 3), (24, 4), (40, 2)])])]
            substitutes = dict(Device=Device, VRAM=VRAM, checkpoint_identity=lambda _: {},
                               Shards=lambda _: None, trace_cases=lambda _: iter(cases),
                               host_memory=lambda: 2 << 30,
                               expert_extents=lambda *_: [(1, [(root / "weights", 0, 3)])])
            for name, substitute in substitutes.items():
                stack.enter_context(patch.object(tier, name, substitute))
            tier.run(SimpleNamespace(vram_mib=256, second_vram_mib=384, ram_mib=128,
                                     reserve_mib=256, staging_mib=0,
                                     gpu=0, second_gpu=1, layer_cut=24, verified=root / "verified",
                                     output=root / "report", model=root, trace=[root],
                                     order="serial"))
            report = json.loads((root / "report").read_text())
        self.assertEqual(installs, [(0, (23, 3)), (1, (24, 4)), (1, (40, 2))])
        self.assertEqual(activates, [0, 1])
        self.assertEqual(closes, [1, 0])
        self.assertEqual([device["vram_hits"] for device in report["devices"]], [1, 2])
        self.assertEqual([device["requested_vram_bytes"] >> 20 for device in report["devices"]],
                         [256, 384])
        self.assertEqual(report["ram"]["budget_bytes"] >> 20, 128)
        self.assertEqual(report["ram"]["pread_payload_bytes"], 9)


if __name__ == "__main__":
    unittest.main()
