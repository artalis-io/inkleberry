#!/usr/bin/env python3
"""Check exact Small CUDA route selection with synthetic ties and no checkpoint."""

import argparse
from contextlib import ExitStack
import ctypes as C
from pathlib import Path

from inkling2_small_text import CudaProjections, DeviceExperts, EXPERTS, HIDDEN, Route, TOP_K


def run(library, gpu):
    with ExitStack() as cleanup:
        device = CudaProjections(library, gpu, cleanup)
        DeviceExperts(device, 0, 0, cleanup, device_route=True)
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
    print("Small CUDA ties, uncorrected coefficients and missing slots passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    run(args.library, args.gpu)
