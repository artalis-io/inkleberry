#!/usr/bin/env python3
"""Compare Small's striped prompt with the same one-device arithmetic, without a checkpoint."""

import argparse
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import math
from pathlib import Path
from types import SimpleNamespace

from inkling2_small_text import CudaProjections, DeviceExperts, EXPERTS, HIDDEN, Route, TOP_K, View


def exercise(library, layer):
    nvfp4 = layer < 40
    size = HIDDEN * HIDDEN // (2 if nvfp4 else 1)
    scales = C.create_string_buffer(HIDDEN * HIDDEN // (16 if nvfp4 else 32))
    C.memset(scales, 0x38 if nvfp4 else 117, C.sizeof(scales))
    weights = C.create_string_buffer(size)
    outer = C.c_float(0.001)
    matrix = C.create_string_buffer(2 * EXPERTS * HIDDEN)
    count = 129
    vector = C.c_float * HIDDEN
    inputs = (vector * count)(*(vector(1 + i / 128) for i in range(count)))

    def expert(index, slot, views):
        assert index == layer
        # The device upload is synchronous. Consecutive slots get different
        # weights so returning a different rank or row changes the sum.
        pattern = (0x11 * (1 + slot % 5)) if nvfp4 else (0x38 + slot % 7)
        C.memset(weights, pattern if slot < 2 * TOP_K else 0, size)
        for bank in range(2):
            views[bank] = View(C.addressof(weights), C.addressof(scales), C.addressof(outer),
                               size >> bank, C.sizeof(scales) >> bank, 4, 1, HIDDEN, HIDDEN >> bank,
                               1, nvfp4)

    loader = SimpleNamespace(expert=expert, expert_ram=None)
    with ExitStack() as cleanup:
        def make(gpu, decode=False):
            device = CudaProjections(library, gpu, cleanup)
            return DeviceExperts(device, 2 << 30, 0, cleanup, device_route=True,
                                 prompt_overlap=True, prompt_reuse=4, decode_overlap=decode)

        caches = [make(0), make(1)]
        control = make(0, decode=True)
        for owner, peer in zip(caches, reversed(caches)):
            owner.bind_stripe(peer)

        def project(cache, chosen):
            bias = (C.c_float * EXPERTS)()
            for slot in chosen:
                bias[slot] = 1
            rows = type(inputs).from_buffer_copy(inputs)
            cache.prompt(loader, layer, C.addressof(matrix), bias, rows, count)
            if not all(math.isfinite(row[0]) and row[0] for row in rows) or rows[0][0] == rows[-1][0]:
                raise AssertionError("Invalid synthetic projection")
            return bytes(rows)

        def fail(*args):
            raise RuntimeError("Injected refill failure")

        loader.expert = fail
        try:
            project(caches[0], range(TOP_K))
        except RuntimeError as error:
            if str(error) != "Injected refill failure":
                raise
        else:
            raise AssertionError("Missing refill failure")
        loader.expert = expert
        # Exercise the singleton fallback with one resident pick and
        # seven missing picks, including the last activation slot.
        project(control, range(TOP_K))
        bias = (C.c_float * EXPERTS)()
        for slot in [0, *range(TOP_K, 2 * TOP_K - 1)]:
            bias[slot] = 1

        def decode(split):
            output = vector()
            route = Route()
            gpu = control.projections
            gpu.check(gpu.lib.ifn_small_cuda_decode_overlap(
                gpu.work, layer, gpu.router_address(layer, C.addressof(matrix)),
                bias, inputs[0], C.byref(route), None, output))
            if route.missing.bit_count() != (TOP_K - 1 if split else 0):
                raise AssertionError("Unexpected singleton residency")
            if split:
                for slot in route.ids:
                    control.access(loader, layer, slot)
                gpu.check(gpu.lib.ifn_small_cuda_prompt_project(gpu.work, layer, None, output, 1))
            if not all(math.isfinite(x) for x in output) or not any(output):
                raise AssertionError("Invalid singleton projection")
            return bytes(output)

        if decode(True) != decode(False):
            raise AssertionError("Split singleton differs from resident execution")
        for selected in (range(TOP_K), range(0, 2 * TOP_K, 2), range(1, 2 * TOP_K, 2), range(TOP_K)):
            if hasattr(control.projections.lib, "ifn_small_cuda_ep_sum_version") and selected == range(TOP_K):
                # The zero router gives unit coefficients. Pad each stripe
                # with zero experts and add the two control sums in FP32.
                halves = [array("f", project(control, [*selected[i::2], *range(16, 20)])) for i in (0, 1)]
                expected = array("f", (a + b for a, b in zip(*halves, strict=True))).tobytes()
            else:
                expected = project(control, selected)
            for cache in caches:
                if project(cache, selected) != expected:
                    raise AssertionError((layer, cache.projections.gpu, selected))

        if hasattr(control.projections.lib, "ifn_small_cuda_scan_overwrite"):
            # Recycle four slots per stripe, with immutable pinned source
            # views kept alive until both uploaders drain after each pass.
            selected = range(TOP_K)
            expected = project(caches[0], selected)
            sources = []
            for slot in selected:
                address = control.projections.allocate_source(size)
                cleanup.callback(control.projections.free_source, address)
                C.memset(address, 0x11 * (1 + slot % 5) if nvfp4 else 0x38 + slot % 7, size)
                sources.append(address)

            def stable(index, slot, views):
                expert(index, slot, views)
                for view in views:
                    view.weights = sources[slot]

            pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
            previous = SimpleNamespace(expert_ram=None, expert=lambda _, slot, out: expert(layer, slot + 16, out))
            for cache, peer in zip(caches, reversed(caches)):
                cache.close()
                cache.prompt_scan = cache.reuse_slots = True
                cache.bind_stripe(peer, pool)
                if hasattr(control.projections.lib, "ifn_small_cuda_scan_staged"):
                    cache.enable_scan_staging()
                for slot in range(cache.projections.gpu, TOP_K, 2):
                    cache.access(previous, layer + 1, slot)
                cache.budget = cache.resident
            loader.expert = stable
            loader.expert_ram = SimpleNamespace(
                entries=OrderedDict.fromkeys((layer, e) for e in selected), pinned=set())
            if project(caches[0], selected) != expected or any(c.reused != 4 for c in caches):
                raise AssertionError("Recycled scan slots differ from synchronous projections")
            if hasattr(control.projections.lib, "ifn_small_cuda_scan_upload"):
                for cache in caches:
                    cache.close()
                if project(caches[0], selected) != expected or any(c.reused != 4 for c in caches):
                    raise AssertionError("Fresh scan slots differ from synchronous projections")
    print("Striped layer", layer, "matched all local, remote and mixed projections after abort")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    for layer in (0, 40):
        exercise(args.library, layer)
