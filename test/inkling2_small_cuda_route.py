#!/usr/bin/env python3
"""Check exact Small CUDA route selection with synthetic ties and no checkpoint."""

import argparse
from contextlib import ExitStack
import ctypes as C
from pathlib import Path

from inkling2_small_text import CudaProjections, DeviceExperts, EXPERTS, HIDDEN, ResidentWeights, Route, TOP_K


def split_window(device, address, cleanup, reuse):
    # Tied rows select slots 0..7. The first is the only nonzero expert.
    # Retire its descriptor and overwrite its weights immediately after
    # submission. Its original contribution must survive the late pass.
    lib, work = device.lib, device.work
    size = HIDDEN * HIDDEN // 2

    def allocate(value):
        data = (C.c_ubyte * size)()
        C.memset(data, value, size)
        pointer = C.c_void_p()
        device.check(lib.ifn_small_cuda_cache_upload(
            device.gpu, (C.c_void_p * 1)(C.addressof(data)), (C.c_size_t * 1)(size),
            1, C.byref(pointer)))
        cleanup.callback(device.free_router, pointer)
        return pointer

    values, scales, zero = allocate(0x22), allocate(0x38), allocate(0)
    active = ResidentWeights(values, scales, values, scales, 0.001, 0.001, 1)
    empty = ResidentWeights(zero, scales, zero, scales, 0.001, 0.001, 1)

    def update(slot, descriptor):
        device.check(lib.ifn_small_cuda_route_update(
            work, 0, slot, C.byref(descriptor) if descriptor else None))

    for slot in range(TOP_K):
        update(slot, active if slot == 0 else empty)
    vector = C.c_float * HIDDEN
    bias = (C.c_float * EXPERTS)()
    count = 63 if reuse > 1 else 64
    routes = (Route * count)()
    inputs = (vector * count)(*(vector(i + 1) for i in range(count)))
    reference = (vector * count)()
    for x, y in zip(inputs, reference):
        device.check(lib.ifn_small_cuda_route_group(
            work, 0, address, bias, x, C.byref(Route()), None, y))
    assert len({y[0] for y in reference}) == count
    update(7, None)

    def counters():
        counts = lib.ifn_small_cuda_prompt_counts
        counts.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
        result = (C.c_ulonglong * 3)()
        device.check(counts(work, result))
        return list(result)

    output = (vector * count)()
    begin = lib.ifn_small_cuda_prompt_overlap
    begin.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_int]
    project = lib.ifn_small_cuda_prompt_project
    project.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_int]
    abort = lib.ifn_small_cuda_prompt_abort
    abort.argtypes = [C.c_void_p]
    try:
        device.check(begin(work, 0, address, bias, inputs, routes, count))
        assert all(r.missing == 128 for r in routes)
        device.check(abort(work))
        device.check(begin(work, 0, address, bias, inputs, routes, count))
        assert project(work, 0, None, output, count) == 1  # missing slot
        if reuse > 1:
            before = counters()
        device.check(begin(work, 0, address, bias, inputs, routes, count))
        update(0, None)
        overwrite = lib.ifn_small_cuda_cache_overwrite
        overwrite.argtypes = [C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p),
                              C.POINTER(C.c_size_t), C.c_size_t]
        zeros = (C.c_ubyte * (size // 4))()
        device.check(overwrite(device.gpu, values, size, (C.c_void_p * 4)(*([C.addressof(zeros)] * 4)),
                               (C.c_size_t * 4)(*([size // 4] * 4)), 4))
        update(0, empty)
        update(7, empty)
        device.check(project(work, 0, None, output, count))
        assert bytes(output) == bytes(reference)
        if reuse > 1:
            delta = [y - x for x, y in zip(before, counters())]
            assert delta == ([8, 8, 120] if reuse == 4 else [8, 248, 0]), delta
    finally:
        device.check(abort(work))
    print("Small split-window abort, incomplete refill and in-flight retirement passed")


def run(library, gpu, overlap=False, reuse=1):
    with ExitStack() as cleanup:
        device = CudaProjections(library, gpu, cleanup)
        DeviceExperts(device, 0, 0, cleanup, device_route=True, prompt_reuse=reuse)
        matrix = C.create_string_buffer(2 * EXPERTS * HIDDEN)
        address = device.router_address(0, C.addressof(matrix))
        vector = C.c_float * HIDDEN
        # All sigmoid scores are 0.5. Bias affects rank only. An empty table
        # forces a miss in every slot and must leave the caller's output alone.
        for favored in ([], list(range(31, EXPERTS, 32)), [383, 128, 31, 32, 63, 64, 0, 256, 200]):
            bias = (C.c_float * EXPERTS)()
            for index in favored:
                bias[index] = 1
            route, output = Route(), vector(17)
            device.check(device.lib.ifn_small_cuda_route_group(
                device.work, 0, address, bias, vector(), C.byref(route), None, output))
            expected = sorted(sorted(range(EXPERTS), key=lambda i: -bias[i])[:TOP_K])
            if list(route.ids) != expected or list(route.coefficients) != [1.0] * TOP_K:
                raise AssertionError((expected, list(route.ids), list(route.coefficients)))
            if route.missing != (1 << TOP_K) - 1 or output[0] != 17:
                raise AssertionError("Incomplete route used resident expert output")
        if overlap:
            split_window(device, address, cleanup, reuse)
    print("Small CUDA ties, uncorrected coefficients and missing slots passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--reuse", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    if args.reuse > 1 and not args.overlap:
        parser.error("--reuse requires --overlap")
    run(args.library, args.gpu, args.overlap, args.reuse)
