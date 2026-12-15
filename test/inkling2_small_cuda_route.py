#!/usr/bin/env python3
"""Check exact Small CUDA route selection with synthetic ties and no checkpoint."""

import argparse
from contextlib import ExitStack
import ctypes as C
import random
from pathlib import Path

from inkling2_small_text import CudaProjections, DeviceExperts, EXPERTS, HIDDEN, ResidentWeights, Route, TOP_K, prompt_tiles


def split_window(device, address, cleanup, reuse, layer, rows):
    # Tied rows select slots 0..7. The first is the only nonzero expert.
    # Retire its descriptor and overwrite its weights immediately after
    # submission. Its original contribution must survive the late pass.
    lib, work = device.lib, device.work
    nvfp4 = layer == 0
    size = HIDDEN * HIDDEN // (2 if nvfp4 else 1)

    def allocate(value, alternate=None):
        data = (C.c_ubyte * size)()
        C.memset(data, value, size)
        if alternate is not None:
            # Distinct neighboring down-projection channels catch warps
            # that overwrite the same result or read the same row.
            stride = size // (2 * HIDDEN)
            for i in range(1, HIDDEN, 2):
                C.memset(C.addressof(data) + i * stride, alternate, stride)
        pointer = C.c_void_p()
        device.check(lib.ifn_small_cuda_cache_upload(
            device.gpu, (C.c_void_p * 1)(C.addressof(data)), (C.c_size_t * 1)(size),
            1, C.byref(pointer)))
        cleanup.callback(device.free_router, pointer)
        return pointer

    values = allocate(0x22, 0x33) if nvfp4 else allocate(0x38, 0x40)
    scales, zero = allocate(0x38 if nvfp4 else 117), allocate(0)
    active = ResidentWeights(values, scales, values, scales, 0.001, 0.001, nvfp4)
    empty = ResidentWeights(zero, scales, zero, scales, 0.001, 0.001, nvfp4)

    def update(slot, descriptor):
        device.check(lib.ifn_small_cuda_route_update(
            work, layer, slot, C.byref(descriptor) if descriptor else None))

    for slot in range(TOP_K):
        update(slot, active if slot == 0 else empty)
    vector = C.c_float * HIDDEN
    bias = (C.c_float * EXPERTS)()
    count = rows or (63 if reuse > 1 else 64)
    routes = (Route * count)()
    # Consecutive integers above 256 alias in BF16. Spread large windows
    # across exponents so every row still has a distinct scalar oracle.
    inputs = (vector * count)(*(vector((1 + i % 128 / 128) * 2 ** (3 + i // 128)
                                      if count > 256 else i + 1) for i in range(count)))
    reference = (vector * count)()
    for x, y in zip(inputs, reference):
        device.check(lib.ifn_small_cuda_route_group(
            work, layer, address, bias, x, C.byref(Route()), None, y))
        # Only slot zero contributes, with coefficient one. Use the
        # independent single-warp direct launch as the bitwise oracle.
        direct = vector()
        device.check(lib.ifn_small_cuda_expert_resident(
            work, values, scales, active.up_outer, values, scales, active.down_outer, nvfp4, x, direct))
        assert direct[0] != direct[1] and bytes(y) == bytes(direct)
    assert len({y[0] for y in reference}) == count
    update(7, None)

    def counters():
        return list(prompt_tiles(device, reuse).values())

    output = (vector * count)()
    begin = lib.ifn_small_cuda_prompt_overlap
    begin.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_int]
    project = lib.ifn_small_cuda_prompt_project
    project.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_int]
    abort = lib.ifn_small_cuda_prompt_abort
    abort.argtypes = [C.c_void_p]
    split = lib.ifn_small_cuda_decode_overlap
    split.argtypes = lib.ifn_small_cuda_route_group.argtypes
    route = Route()

    if count >= 128 and reuse == 4:
        # Eleven groups force two 32-expert refills and a short tail. A
        # single positive coordinate selects one group of eight per row.
        groups = 11
        slots = groups * TOP_K
        matrix = (C.c_uint16 * (EXPERTS * HIDDEN))()
        for i in range(slots):
            matrix[i * HIDDEN + i // TOP_K] = 0x3f80
        router = device.router_address(2, C.addressof(matrix))
        probes = (vector * 129)() if count > 128 else (vector * 128)()
        oracle = (vector * len(probes))()
        order = (C.c_int * (len(probes) * TOP_K))(*range(len(probes) * TOP_K))
        for i in range(slots):
            update(i, active if i % TOP_K == 0 else empty)
        for i, x in enumerate(probes):
            x[i % groups] = i + 1
            r = Route()
            device.check(lib.ifn_small_cuda_route_group(
                work, layer, router, bias, x, C.byref(r), None, oracle[i]))
            assert list(r.ids) == list(range(i % groups * TOP_K, (i % groups + 1) * TOP_K))
        assert any(bytes(oracle))
        try:
            for resident, limit in ((0, 40), (8, 72), (0, slots), (8, slots)):
                for i in range(slots):
                    update(i, (active if i % TOP_K == 0 else empty) if i < resident else None)
                device.check(begin(work, layer, router, bias, probes, routes, len(probes)))
                for i in range(resident, limit):
                    update(i, active if i % TOP_K == 0 else empty)
                if limit == 40:
                    device.check(abort(work))
                    continue
                C.memset(output, 0, C.sizeof(output))
                status = project(work, layer, None if resident else order, output, len(probes))
                if limit < slots:
                    assert status == 1
                else:
                    device.check(status)
                    assert C.string_at(output, C.sizeof(oracle)) == bytes(oracle)
        finally:
            device.check(abort(work))
            for i in range(slots):
                update(i, None)
        print(f"Small layer {layer} multi-group refill, abort and ordered reduction passed")

    def scalar(missing):
        device.check(split(work, layer, address, bias, inputs[0], C.byref(route), None, output[0]))
        assert route.missing == missing

    try:
        # Exercise non-contiguous holes and both endpoints of the sorted order.
        for mask in (128, 1, 0x55, 0xfe, 0xff, 0):
            for i in range(TOP_K):
                update(i, None if mask & (1 << i) else (active if i == 0 else empty))
            scalar(mask)
            if mask == 255:
                assert project(work, layer, None, output, 1) == 1
                continue
            if mask:
                assert split(work, layer, address, bias, inputs[0], C.byref(route), None, output[0]) == 1
                assert project(work, layer, None, output, 1) == 1
                scalar(mask)
                device.check(abort(work))
                scalar(mask)
                for i in range(TOP_K):
                    if mask & (1 << i):
                        update(i, active if i == 0 else empty)
                device.check(project(work, layer, None, output, 1))
            assert bytes(output[0]) == bytes(reference[0])
        update(7, None)
        scalar(128)
        update(0, None)
        update(0, empty)
        update(7, empty)
        device.check(project(work, layer, None, output, 1))
        assert bytes(output[0]) == bytes(reference[0])
        update(0, active)
        update(7, None)
    finally:
        device.check(abort(work))

    # Put the only contributing expert in the late range. Its packed
    # input must survive early scratch reuse, including vector boundaries.
    # Exercise every possible tail following a full eight-row tile.
    widths = range(9, 17) if reuse == 8 else (3,)
    late = (vector * max(widths))()
    expected = (vector * max(widths))()
    for i, x in enumerate(late):
        for j in (0, 1, 7, 8, 31, 32, HIDDEN - 2, HIDDEN - 1):
            x[j] = (i + 1) * (1 + j % 13) / 7
        device.check(lib.ifn_small_cuda_expert_resident(
            work, values, scales, active.up_outer, values, scales, active.down_outer, nvfp4, x, expected[i]))
    assert len({y[0] for y in expected}) == len(late)
    update(7, empty)
    for width in widths:
        update(0, None)
        try:
            device.check(begin(work, layer, address, bias, late, routes, width))
            assert all(r.missing == 1 for r in routes[:width])
            update(0, active)
            device.check(project(work, layer, None, output, width))
            length = C.sizeof(vector) * width
            assert C.string_at(output, length) == C.string_at(expected, length)
        finally:
            device.check(abort(work))
    update(7, None)

    try:
        device.check(begin(work, layer, address, bias, inputs, routes, count))
        assert all(r.missing == 128 for r in routes)
        device.check(abort(work))
        device.check(begin(work, layer, address, bias, inputs, routes, count))
        assert project(work, layer, None, output, count) == 1  # missing slot
        if reuse > 1:
            before = counters()
        device.check(begin(work, layer, address, bias, inputs, routes, count))
        update(0, None)
        overwrite = lib.ifn_small_cuda_cache_overwrite
        overwrite.argtypes = [C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p),
                              C.POINTER(C.c_size_t), C.c_size_t]
        zeros = (C.c_ubyte * (size // 4))()
        device.check(overwrite(device.gpu, values, size, (C.c_void_p * 4)(*([C.addressof(zeros)] * 4)),
                               (C.c_size_t * 4)(*([size // 4] * 4)), 4))
        update(0, empty)
        update(7, empty)
        device.check(project(work, layer, None, output, count))
        assert bytes(output) == bytes(reference)
        if reuse > 1:
            delta = [y - x for x, y in zip(before, counters())]
            if hasattr(lib, "ifn_small_cuda_dense_rows"):
                dense = nvfp4 and reuse == 4 and count >= lib.ifn_small_cuda_dense_rows()
                octets, tail = divmod(count, 8) if dense else (0, count)
                quads, tail = divmod(tail, 4)
                pairs, singles = divmod(tail, 2)
                groups = [singles, pairs, 0, quads, 0, 0, 0, octets]
            elif len(delta) == 8:
                octets, tail = divmod(count, 8)
                groups = [int(i == tail) for i in range(1, 8)] + [octets]
            else:
                octets, tail = divmod(count, 8) if reuse == 8 else (0, count)
                quads, tail = divmod(tail, 4) if reuse >= 4 else (0, tail)
                pairs, singles = divmod(tail, 2)
                groups = [singles, pairs, quads]
                if reuse == 8:
                    groups.append(octets)
            assert delta == [TOP_K * n for n in groups], delta
    finally:
        device.check(abort(work))
    print(f"Small layer {layer} split-window abort, incomplete refill and in-flight retirement passed")


def prompt_parity(device):
    # Signed BF16 weights at 1/128 and non-dyadic inputs exercise every
    # reduction lane. Compare the entire route packet, including coefficients.
    rng = random.Random(91)
    signs = rng.randbytes(HIDDEN * EXPERTS).translate(bytes(0x3c if i < 128 else 0xbc for i in range(256)))
    data = bytearray(2 * len(signs))
    data[1::2] = signs
    matrix = (C.c_ubyte * len(data)).from_buffer(data)
    address = device.router_address(1, C.addressof(matrix))
    vector = C.c_float * HIDDEN
    inputs = (vector * 17)(*(vector(*(rng.uniform(-1, 1) for _ in range(HIDDEN))) for _ in range(17)))
    reference = (Route * len(inputs))()
    bias = (C.c_float * EXPERTS)()
    lib = device.lib
    for row, route in zip(inputs, reference):
        device.check(lib.ifn_small_cuda_route_group(
            device.work, 1, address, bias, row, C.byref(route), None, vector()))
    if len({tuple(r.ids) for r in reference}) != len(inputs):
        raise AssertionError("Insufficient route diversity")
    select = lib.ifn_small_cuda_prompt_routes
    select.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_int]
    abort = lib.ifn_small_cuda_prompt_abort
    abort.argtypes = [C.c_void_p]
    for count in range(2, len(inputs) + 1):
        routes = (Route * count)()
        device.check(select(device.work, 1, address, bias, inputs, routes, count))
        device.check(abort(device.work))
        if bytes(routes) != bytes(reference)[:C.sizeof(routes)]:
            raise AssertionError(f"Grouped router differs from scalar at {count} rows")
    print("Small scalar and grouped route packets matched for widths 2–17")


def run(library, gpu, overlap=False, reuse=1, rows=None):
    with ExitStack() as cleanup:
        device = CudaProjections(library, gpu, cleanup)
        DeviceExperts(device, 0, 0, cleanup, device_route=True, prompt_reuse=reuse)
        prompt_parity(device)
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
            for layer in (0, 40):
                split_window(device, address, cleanup, reuse, layer, rows)
    print("Small CUDA ties, uncorrected coefficients and missing slots passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--reuse", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--rows", type=int, choices=(128, 256, 512, 1023, 1024))
    args = parser.parse_args()
    if (args.reuse > 1 or args.rows) and not args.overlap:
        parser.error("--reuse and --rows require --overlap")
    run(args.library, args.gpu, args.overlap, args.reuse, args.rows)
