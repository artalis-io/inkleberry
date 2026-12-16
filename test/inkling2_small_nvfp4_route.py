#!/usr/bin/env python3
"""Exercise the private native FP4x4 projection with real bytes and controlled routing."""
import argparse
from contextlib import ExitStack
import ctypes as C
from pathlib import Path

import numpy as np

from inkling2_small_nvfp4 import activate, inputs, metrics, projection
from inkling2_small_text import (CudaProjections, DeviceExperts, EXPERTS, HIDDEN, NATIVE_FP4,
                                 ResidentWeights, Route, TOP_K, check_native_profile)


def check(device, cleanup, model, capture, layer, large):
    lib, work = device.lib, device.work
    version = check_native_profile(lib, NATIVE_FP4)
    cache = DeviceExperts(device, 0, 0, cleanup, device_route=True, prompt_reuse=4,
                          decode_overlap=True, prompt_overlap=True)
    expert, x = inputs(capture, layer, 17)
    up, w, a = projection(model, layer, expert, "w13")
    down, v, b = projection(model, layer, expert, "w2")
    reference = (activate(x.astype(float) @ w.T, a) @ v.T) * b

    def upload(data):
        ptr = C.c_void_p()
        src = C.create_string_buffer(data)
        device.check(lib.ifn_small_cuda_cache_upload(
            device.gpu, (C.c_void_p * 1)(C.addressof(src)), (C.c_size_t * 1)(len(data)), 1, C.byref(ptr)))
        cleanup.callback(device.free_router, ptr)
        return ptr.value

    u, d = upload(up), upload(down)
    zero = upload(bytes(len(up)))
    us, ds = u + HIDDEN*HIDDEN//2, d + HIDDEN*HIDDEN//4
    active = ResidentWeights(u, us, d, ds, a, b, 1)
    empty = ResidentWeights(zero, us, zero, ds, a, b, 1)
    matrix = C.create_string_buffer(2 * EXPERTS * HIDDEN)
    router = device.router_address(layer, C.addressof(matrix))
    bias = (C.c_float * EXPERTS)()
    begin = lib.ifn_small_cuda_prompt_overlap
    begin.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_int]
    saved = None
    # Ties select 0..7 with unit coefficients. Alternate early and late
    # contribution and replace the active descriptor between windows.
    cases = [(17, 0, 7), (17, 7, 7)]
    if version == 2:
        # Exercise the last narrow and first wide logical rows with
        # identical input data, including an initially absent expert.
        cases.extend([(128, 3, 5), (129, 5, 5)])
    if large:
        cases.append((4097, 3, 5))
    for n, slot, missing in cases:
        rows = np.arange(n) % len(x)
        data = x[rows].copy()
        routes = (Route * n)()
        output = np.empty_like(data)
        for i in range(TOP_K):
            cache.update_route((layer, i), None if i == missing else (active if i == slot else empty))
        try:
            device.check(begin(work, layer, router, bias, data.ctypes.data, routes, n))
            if any(r.missing != 1 << missing or r.coefficients[slot] != 1 for r in routes):
                raise ValueError("Unexpected controlled routing")
            cache.update_route((layer, missing), active if missing == slot else empty)
            device.check(lib.ifn_small_cuda_prompt_project(work, layer, None, output.ctypes.data, n))
        finally:
            device.check(lib.ifn_small_cuda_prompt_abort(work))
        if saved is None:
            saved = output.copy()
        if not np.array_equal(output, saved[rows]):
            raise ValueError("Native result changed with tile, lane or residency")
        error = metrics(output, reference[rows])["relative_l2"]
        print(layer, expert, n, slot, error, flush=True)
        if error > 2e-4:
            raise ValueError("Native projection differs from FP64 expert")
    cache.report()  # Includes sticky out-of-range validation.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    for layer in (0, 19, 39):
        with ExitStack() as stack:
            check(CudaProjections(args.library, 0, stack), stack, args.model, args.capture, layer, args.large)
