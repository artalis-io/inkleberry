#!/usr/bin/env python3
"""Exercise the standalone Small loader's bounded expert cache."""

from pathlib import Path
from types import SimpleNamespace
from threading import Event
from unittest.mock import patch
import ctypes as C
import mmap
import tempfile
import unittest

from inkling2_small_text import EXPERTS, ExpertRAM, Loader, expert_capacity, ram_traffic


class ExpertRAMTest(unittest.TestCase):
    def setUp(self):
        self.cache = ExpertRAM(6)
        self.addCleanup(self.cache.files.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name) / "data.bin"
        self.data.write_bytes(b"abcdefghijklmnopqrstuvwxyz")

    def get(self, key, start, size):
        return self.cache.get(key, size, lambda: self.cache.read(self.data, start, size))

    def test_read_window_only_runs_with_room_for_complete_bank(self):
        self.cache.enable_reads(7)
        self.assertIsNone(self.cache.reader)

    def test_one_pending_read_uses_final_buffers_and_preserves_order(self):
        self.live = {}
        cache = ExpertRAM(24, 8, self)
        next_started = Event()
        proceed = Event()
        original = cache.read

        def read(path, offset, length, target):
            if offset == 8:
                next_started.set()
                if not proceed.wait(5):
                    raise AssertionError("Reader stalled")
            return original(path, offset, length, target)

        cache.read = read
        def banks(layer, i):
            return [(1, 1, [(self.data, 8 * i + n, 2) for n in (0, 2, 4, 6)])]

        with cache.files:
            cache.enable_reads(24)
            loader = SimpleNamespace(expert_extents=banks)
            with cache.window(loader, 0, [0, 0, 1, 2]):
                a = cache.banks((0, 0), banks(0, 0))
                try:
                    self.assertTrue(next_started.wait(5))
                    self.assertEqual(list(cache.entries), [(0, 0)])
                    self.assertEqual(cache.pending[0][0], (0, 1))
                    self.assertIs(a, cache.banks((0, 0), banks(0, 0)))
                    self.assertEqual(bytes(next(iter(self.live.values()))), b"abcd")
                finally:
                    proceed.set()
                for i in (1, 2):
                    cache.banks((0, i), banks(0, i))
            self.assertEqual(list(cache.entries), [(0, 0), (0, 1), (0, 2)])
            self.assertEqual((cache.misses, cache.hits, cache.evictions), (3, 1, 0))
            self.assertEqual((cache.prefetched, cache.read_bytes, cache.resident), (24, 24, 24))
            with cache.window(loader, 0, [2, 0]):
                self.assertFalse(cache.pending)
        self.assertFalse(self.live)

    def test_read_window_aborts_without_leaking_or_publishing(self):
        self.live = {}
        cache = ExpertRAM(8, 8, self)
        with cache.files:
            cache.enable_reads(8)
            for offset, error in ((0, "upload"), (25, "Short expert read")):
                parts = [(1, 1, [(self.data, offset, 4), (self.data, 4, 4)])]
                loader = SimpleNamespace(expert_extents=lambda *_: parts)
                with self.assertRaisesRegex(RuntimeError, error):
                    with cache.window(loader, 0, [0]):
                        if not offset:
                            raise RuntimeError("upload")
                        cache.banks((0, 0), parts)
                self.assertFalse(cache.pending or cache.upcoming or cache.entries or self.live)
                self.assertEqual((cache.locked, cache.resident), (0, 0))

    def test_parallel_reads_publish_in_order_with_bounded_pinning(self):
        cache = ExpertRAM(24, 8, self, pin_after=8, lazy_pages=True)
        self.live = {}
        second = Event()
        release = Event()
        original = cache.read

        def read(path, offset, length, target):
            if offset == 0 and not release.wait(5):
                raise AssertionError("Reader stalled")
            data = original(path, offset, length, target)
            if offset == 8:
                second.set()
            return data

        cache.read = read
        loader = SimpleNamespace(expert_extents=lambda _, i: [(1, 1, [(self.data, i * 8, 8)])])
        with cache.files:
            cache.enable_reads(24, 2)
            with cache.window(loader, 0, [0, 1, 0, 2]):
                try:
                    self.assertTrue(second.wait(5))
                    self.assertEqual(list(cache.pinned), [(0, 1)])
                    self.assertEqual(cache.committed_bytes(), 16)
                    self.assertFalse(cache.entries)
                finally:
                    release.set()
                for i in [0, 1, 0, 2]:
                    data = cache.banks((0, i), loader.expert_extents(0, i))
                    self.assertEqual(bytes(data[0][0]), self.data.read_bytes()[8*i:8*i+8])
                    self.assertLessEqual(cache.committed_bytes(), 24)
            self.assertEqual((cache.read_bytes, cache.prefetched, cache.hits), (24, 24, 1))
            self.assertEqual(len(cache.handles), 1)
        self.assertFalse(self.live)

    def test_parallel_read_abort_releases_all_reservations(self):
        cache = ExpertRAM(16, 16, self)
        self.live = {}
        loader = SimpleNamespace(expert_extents=lambda _, i: [(1, 1, [(self.data, i * 8, 8)])])
        with cache.files:
            cache.enable_reads(16, 4)
            for picks, message in (([0, 1, 2], "budget"), ([0, 1], "order"),
                                   ([3, 0], "Short expert read")):
                with self.assertRaisesRegex(RuntimeError, message):
                    with cache.window(loader, 0, picks):
                        i = 3 if picks[0] == 3 else 1
                        cache.banks((0, i), loader.expert_extents(0, i))
                self.assertFalse(cache.pending or cache.entries or self.live)
                self.assertEqual((cache.locked, cache.committed_bytes()), (0, 0))

    def test_interrupted_parallel_join_drains_before_unpin(self):
        cache = ExpertRAM(16, 16, self)
        self.live = {}
        loader = SimpleNamespace(expert_extents=lambda _, i: [(1, 1, [(self.data, i * 8, 8)])])
        release = Event()
        started = Event()
        original = cache.read
        observed = []

        def read(*args):
            started.set()
            if not release.wait(5):
                raise AssertionError("Reader stalled")
            observed.append(len(self.live))
            return original(*args)

        cache.read = read
        with cache.files:
            cache.enable_reads(16, 2)
            shutdown = cache.reader.shutdown

            def drain(wait):
                release.set()
                shutdown(wait=wait)

            with (patch("concurrent.futures.wait", side_effect=KeyboardInterrupt),
                  patch.object(cache.reader, "shutdown", side_effect=drain),
                  self.assertRaises(KeyboardInterrupt)):
                with cache.window(loader, 0, [0, 1]):
                    self.assertTrue(started.wait(5))
                    raise RuntimeError("abort")
            self.assertEqual(observed, [2, 2])
            self.assertFalse(cache.pending or cache.entries or self.live)

    def test_interrupted_submission_joins_reader_before_unpinning(self):
        self.live = {}
        cache = ExpertRAM(8, 8, self)
        loader = SimpleNamespace(expert_extents=lambda *_: [(1, 1, [(self.data, 0, 8)])])
        order = []

        def interrupt(fn, targets):
            order.append("submit")
            raise KeyboardInterrupt

        def free(address):
            self.free_source(address)
            order.append("free")

        cache.reader = SimpleNamespace(submit=interrupt, shutdown=lambda wait: order.append(("join", wait)))
        cache.allocator = SimpleNamespace(allocate_source=self.allocate_source, free_source=free)
        with cache.files, self.assertRaises(KeyboardInterrupt):
            with cache.window(loader, 0, [0]):
                self.fail("Interrupted submission entered window")
        self.assertEqual(order, ["submit", ("join", True), "free"])
        self.assertFalse(cache.pending or cache.upcoming or self.live)

    def test_capacity_includes_host_only_scalars_at_format_transition(self):
        class Shards:
            def extent(self, key, dtype, shape, index):
                if index != 0 or shape[0] != EXPERTS:
                    raise AssertionError("Expected one representative expert")
                return None, 0, 4 if key.endswith("_amax") else 1

        # Two banks of weight + scale per expert. Only layer 39 has two amax values.
        self.assertEqual(expert_capacity(Shards(), 39, 41), (4 + 8 + 4) * EXPERTS)

    def test_layer_filter_limits_pinned_reads_without_changing_cache_order(self):
        cache = ExpertRAM(24, 8, self, pin_layers=[19, 47])
        self.live = {}
        banks = [(1, 1, [(self.data, 0, 8)])]
        loader = SimpleNamespace(expert_extents=lambda *_: banks)
        with cache.files:
            cache.enable_reads(24, 2)
            for layer in (18, 19, 47):
                with cache.window(loader, layer, [0]):
                    cache.banks((layer, 0), banks)
            self.assertEqual(list(cache.entries), [(18, 0), (19, 0), (47, 0)])
            self.assertEqual(list(cache.pinned), [(19, 0)])
            self.assertEqual((cache.peak_locked, cache.read_bytes), (8, 24))
        self.assertFalse(self.live)

    def test_pin_decode_skips_new_prompt_sources_even_on_error(self):
        self.live = {}
        cache = ExpertRAM(24, 8, self, lazy_pages=True)
        parts = [(1, 1, [(self.data, 0, 4), (self.data, 4, 4)])]
        loader = SimpleNamespace(expert_extents=lambda *_: parts)
        with cache.files:
            cache.enable_reads(24, 2)
            with self.assertRaisesRegex(RuntimeError, "prompt failed"), cache.pageable_prompt():
                with cache.window(loader, 0, [0, 1]):
                    first = cache.banks((0, 0), parts)
                    self.assertFalse(cache.pinned)
                    raise RuntimeError("prompt failed")
            self.assertFalse(cache.pending or cache.pinned)
            with cache.window(loader, 0, [0, 1, 2]):
                self.assertIs(cache.banks((0, 0), parts), first)
                decoded = cache.banks((0, 1), parts)
                cache.banks((0, 2), parts)
            self.assertEqual(list(cache.pinned), [(0, 1)])
            with cache.pageable_prompt():
                self.assertIs(cache.banks((0, 1), parts), decoded)
            self.assertEqual((cache.peak_locked, cache.allocations), (8, 1))
            self.assertEqual(bytes(next(iter(self.live.values()))), b"abcdefgh")
        self.assertFalse(self.live)

    def test_pin_after_keeps_first_payload_pageable(self):
        for delay, budget in ((-1, 8), (17, 8), (12, 0)):
            with self.assertRaises(ValueError):
                ExpertRAM(24, budget, self, pin_after=delay)
        cache = ExpertRAM(24, 8, self, pin_after=12)
        self.live = {}
        banks = [(1, 1, [(self.data, start + n, 2) for n in (0, 2, 4)])
                 for start in (0, 6)]
        with cache.files:
            first = cache.banks("a", banks)
            self.assertFalse(cache.pinned)
            cache.banks("b", banks)
            self.assertEqual(list(cache.pinned), ["b"])
            self.assertIs(cache.banks("a", banks), first)
            self.assertEqual(cache.read_bytes, 24)
            cache.banks("c", banks)
            self.assertEqual(list(cache.pinned), ["c"])
            self.assertEqual(cache.peak_locked, 8)
        self.assertFalse(self.live)

    @unittest.skipUnless(hasattr(mmap, "MADV_WILLNEED"), "needs madvise")
    def test_mapped_banks_share_shard_and_keep_pinned_sources(self):
        self.live = {}
        cache = ExpertRAM(24, 8, self, mapped_pages=True)
        parts = [(1, 1, [(self.data, start + n, 2) for n in (0, 2, 4)])
                 for start in (0, 6)]
        loader = SimpleNamespace(expert_extents=lambda *_: parts)
        with cache.files:
            cache.enable_reads(24, 2)
            with cache.window(loader, 0, [0, 1]):
                pinned = cache.banks((0, 0), parts)
                mapped = cache.banks((0, 1), parts)
            self.assertEqual(pinned, mapped)
            self.assertIs(mapped[0][0].obj, mapped[1][1].obj)
            self.assertEqual((cache.read_bytes, cache.mapped_bytes, cache.locked), (8, 16, 8))
            self.assertEqual(cache.counters()["mapped_bytes"], cache.report()["mapped_payload_bytes"])
            self.assertEqual(bytes(mapped[1][1]), b"ij")
        self.assertFalse(cache.entries or cache.page_maps or self.live)
        self.assertEqual(self.data.read_bytes(), b"abcdefghijklmnopqrstuvwxyz")

    @unittest.skipUnless(hasattr(mmap, "MADV_WILLNEED"), "needs madvise")
    def test_mapped_banks_reject_invalid_extents(self):
        with self.assertRaises(ValueError):
            ExpertRAM(8, lazy_pages=True, mapped_pages=True)
        cache = ExpertRAM(8, mapped_pages=True)
        with cache.files:
            for start in (-1, 25):
                with self.assertRaisesRegex(RuntimeError, "Short mapped"):
                    cache.banks("bad", [(1, 1, [(self.data, start, 2)])])
            self.assertFalse(cache.entries or cache.resident or cache.mapped_bytes)

    def test_lazy_pages_share_one_mapping_and_preserve_borrowed_sources(self):
        cache = ExpertRAM(24, 8, self, lazy_pages=True)
        self.live = {}
        banks = [(1, 1, [(self.data, start + n, 2) for n in (0, 2, 4)])
                 for start in (0, 6)]
        with cache.files:
            pinned = cache.banks("a", banks)
            start = cache.counters()
            pages = cache.banks("b", banks)
            self.assertIs(cache.banks("b", banks), pages)
            self.assertEqual(pages, pinned)
            backing = pages[0][0].obj
            self.assertIsInstance(backing, mmap.mmap)
            self.assertEqual(backing[:], b"abcdghij")
            for row in pages:
                self.assertIs(row[0].obj, backing)
                self.assertIs(row[1].obj, backing)
                self.assertIsInstance(row[2], bytearray)
            cache.banks("c", banks)
            delta = ram_traffic(start, cache.counters())
            self.assertEqual((delta["hits"], delta["misses"], delta["evictions"]), (1, 2, 1))
            self.assertEqual((delta["pread_bytes"], cache.resident, cache.locked), (24, 24, 8))
            self.assertEqual(list(cache.entries), ["b", "c"])
        self.assertFalse(self.live)

    def test_phase_faults_separate_first_touch_from_decode(self):
        cache = self.cache
        usage = [SimpleNamespace(ru_majflt=major, ru_minflt=minor)
                 for major, minor in [(10, 20), (17, 100), (17, 104)]]
        with patch("inkling2_small_text.resource") as resource:
            resource.getrusage.side_effect = usage
            start, prompt, decode = [cache.counters() for _ in usage]
            resource.getrusage.assert_called_with(resource.RUSAGE_SELF)
        for a, b, expected in [(start, prompt, (7, 80)), (prompt, decode, (0, 4))]:
            delta = ram_traffic(a, b)
            self.assertEqual((delta["process_major_faults"], delta["process_minor_faults"]), expected)
        with patch("inkling2_small_text.resource", None):
            absent = cache.counters()
        for key in ("process_major_faults", "process_minor_faults"):
            self.assertIsNone(ram_traffic(absent, absent)[key])

    def test_lazy_pages_short_read_cannot_publish(self):
        cache = ExpertRAM(8, lazy_pages=True)
        parts = [(1, 1, [(self.data, 0, 4), (self.data, 25, 4)])]
        loader = SimpleNamespace(expert_extents=lambda *_: parts)
        cache.storage_bytes = lambda: None
        with cache.files:
            cache.enable_reads(8)
            start = cache.counters()
            with self.assertRaisesRegex(RuntimeError, "Short expert read"):
                with cache.window(loader, 0, [0]):
                    cache.banks((0, 0), parts)
            self.assertFalse(cache.pending or cache.entries or cache.resident)
            delta = ram_traffic(start, cache.counters())
            self.assertEqual(delta["pread_bytes"], 5)
            self.assertIsNone(delta["process_storage_read_bytes"])

    def test_bounded_direct_sources(self):
        cache = ExpertRAM(24, 8, self)
        self.live = {}
        banks = [(1, 1, [(self.data, start + n, 2) for n in (0, 2, 4)])
                 for start in (0, 6)]
        with cache.files:
            pinned = cache.banks("a", banks)
            self.assertEqual([[bytes(x) for x in row] for row in pinned],
                             [[b"ab", b"cd", b"ef"], [b"gh", b"ij", b"kl"]])
            self.assertIsInstance(pinned[0][2], bytearray)
            self.assertEqual(bytes(next(iter(self.live.values()))), b"abcdghij")
            self.assertIs(cache.banks("a", banks), pinned)
            self.assertEqual(cache.read_bytes, 12)
            self.assertIsInstance(cache.banks("b", banks)[0][0], bytearray)
            self.assertEqual((cache.resident, cache.locked), (24, 8))
            cache.banks("c", banks)
            self.assertEqual(list(cache.entries), ["b", "c"])
            self.assertEqual(list(cache.pinned), ["c"])
            self.assertEqual((cache.allocations, cache.peak_locked), (2, 8))
        self.assertFalse(self.live or cache.entries or cache.locked)

    def allocate_source(self, size):
        block = (C.c_ubyte * size)()
        address = C.addressof(block)
        self.live[address] = block
        return address

    def free_source(self, address):
        self.live.pop(address)

    def test_pinned_load_failure_unwinds(self):
        self.live = {}
        cache = ExpertRAM(8, 8, self)
        with cache.files:
            with self.assertRaisesRegex(RuntimeError, "Short expert read"):
                cache.banks("bad", [(1, 1, [(self.data, 0, 4), (self.data, 25, 4)])])
            self.assertFalse(cache.pinned or cache.entries or cache.locked or self.live)
            self.assertEqual(cache.read_bytes, 5)

    def test_pinning_is_a_subset_of_ram(self):
        for budget, allocator in [(9, self), (-1, self), (1, None)]:
            with self.assertRaises(ValueError):
                ExpertRAM(8, budget, allocator)
        self.live = {}
        cache = ExpertRAM(8, 8, self)
        with cache.files:
            cache.banks("oversize", [(1, 1, [(self.data, 0, 4), (self.data, 4, 4),
                                            (self.data, 8, 2)])])
            self.assertFalse(cache.pinned or cache.entries or self.live)

    def test_layer_views_respect_mapping_lifetime(self):
        class Shards:
            calls = 0

            def read(inner, maps, name, dtype, shape):
                inner.calls += 1
                return maps.address(self.data, 0), 1

        for ram in (None, self.cache):
            shards = Shards()
            loader = Loader(shards, None, ram)
            out = (C.c_void_p * 24)()
            try:
                loader.layer(5, out)
                cold = shards.calls
                fields = [bool(p) for p in out]
                loader.layer(0, out)
                self.assertNotEqual(fields, [bool(p) for p in out])
                before = shards.calls
                loader.layer(5, out)
                self.assertEqual(shards.calls - before, 0 if ram else cold)
                self.assertEqual(fields, [bool(p) for p in out])
                self.assertEqual(C.string_at(out[0], 1), b"a")
                self.assertEqual(loader.layer_index, 5)
            finally:
                loader.layer_files.close()

    def test_next_mx_requires_adjacent_resident_bank(self):
        loader = Loader(None, None, self.cache)
        self.addCleanup(loader.layer_files.close)
        loader.layer_index = 39
        buffers = object()
        self.cache.entries[(39, 0)] = self.cache.entries[(40, 0)] = self.cache.entries[(41, 0)] = (1, buffers)
        with patch.object(loader, "expert_extents", return_value="banks") as extents, \
                patch.object(loader, "expert_views") as views:
            for layer, expert in ((41, 0), (40, 1), (39, 0)):
                with self.assertRaisesRegex(RuntimeError, "resident RAM"):
                    loader.next_mx_expert(layer, expert, None)
            loader.layer_index = 38
            with self.assertRaisesRegex(RuntimeError, "resident RAM"):
                loader.next_mx_expert(39, 0, None)
            extents.assert_not_called()
            loader.layer_index = 39
            loader.next_mx_expert(40, 0, None)
            extents.assert_called_once_with(40, 0)
            views.assert_called_once_with("banks", None, buffers)
            self.assertEqual(self.cache.misses, 0)
            with self.assertRaisesRegex(RuntimeError, "outside the current layer"):
                loader.expert(40, 0, None)

    def test_reads_exact_ranges_and_evicts_least_recently_used(self):
        first = self.get("a", 1, 3)
        self.assertEqual(self.get("b", 6, 3), b"ghi")
        self.assertIs(self.get("a", 1, 3), first)
        self.assertEqual(self.get("c", 9, 3), b"jkl")
        self.assertEqual(list(self.cache.entries), ["a", "c"])
        self.assertEqual(self.cache.report()["pread_payload_bytes"], 9)
        self.assertEqual(self.cache.report()["peak_resident_payload_bytes"], 6)
        self.assertEqual(self.cache.report()["hits"], 1)
        self.assertEqual(self.cache.report()["evictions"], 1)

    def test_oversized_expert_is_borrowed_without_admission(self):
        self.get("a", 0, 3)
        direct = self.get("big", 18, 8)
        self.assertIs(self.cache.current, direct)
        self.assertEqual(direct, b"stuvwxyz")
        self.assertEqual(self.cache.resident, 3)
        self.get("a", 0, 3)
        self.assertIsNone(self.cache.current)

    def test_short_read_does_not_publish_partial_expert(self):
        with self.assertRaisesRegex(RuntimeError, "Short expert read"):
            self.get("truncated", 25, 2)
        self.assertNotIn("truncated", self.cache.entries)
        self.assertEqual(self.cache.resident, 0)
        self.assertEqual(self.cache.report()["pread_payload_bytes"], 1)


if __name__ == "__main__":
    unittest.main()
