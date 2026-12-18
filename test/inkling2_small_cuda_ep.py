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
import statistics
import time
from types import SimpleNamespace

from inkling2_small_text import CudaProjections, DeviceExperts, EXPERTS, HIDDEN, Route, TOP_K, View


def resident_decode(layer, owner, peer, matrix, inputs, measure):
    """Time one exact routed projection, with all weights already on the selected GPUs."""
    gpu = owner.projections
    lib = gpu.lib
    delegate = lib.ifn_small_cuda_decode_peer
    delegate.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Route), C.c_void_p, C.c_uint]
    bias = (C.c_float * EXPERTS)(*([1] * TOP_K))
    router = gpu.router_address(layer, C.addressof(matrix))
    route = Route()
    output = (C.c_float * HIDDEN)()

    def hide(mask):
        for slot in range(TOP_K):
            key = layer, slot
            owner.update_route(key, None if mask & (1 << slot) else C.byref(owner.descriptor(key)))

    def run(mask, row, late=0, abort=False):
        start = time.perf_counter_ns()
        gpu.check(lib.ifn_small_cuda_decode_overlap(
            gpu.work, layer, router, bias, row, C.byref(route), None, output))
        if route.missing != (mask | late) or list(route.ids) != list(range(TOP_K)):
            raise AssertionError("Unexpected resident route")
        if mask:
            gpu.check(delegate(gpu.work, peer.projections.work, C.byref(route), row, mask))
            if abort:
                gpu.check(lib.ifn_small_cuda_prompt_abort(gpu.work))
                return None
            if late:
                key = layer, late.bit_length() - 1
                owner.update_route(key, C.byref(owner.descriptor(key)))
            gpu.check(lib.ifn_small_cuda_prompt_project(gpu.work, layer, None, output, 1))
        return time.perf_counter_ns() - start, bytes(output)

    # Vary inputs so a stale peer row fails even on repeated masks. Both
    # tables start fully resident. Hide descriptors only after stream drain.
    ref = [run(0, row)[1] for row in inputs[:8]]
    if len(set(ref)) != len(ref) or len(set(route.coefficients)) != TOP_K:
        raise AssertionError("Resident fixture needs distinct projections")
    hide(0x55)
    run(0x55, inputs[2], abort=True)
    hide(0xD5)
    if run(0x55, inputs[3], late=0x80)[1] != ref[3]:
        raise AssertionError("Peer projection with a late local slot differs after abort")
    masks = (0, 1, 0x11, 0x49, 0x55, 0xAA, 0xAB, 0x77, 0xFE)
    samples = {mask: [] for mask in masks}
    for repeat in range(6 if measure else 1):
        for mask in (masks if repeat % 2 == 0 else reversed(masks)):
            hide(mask)
            for i in range(40 if measure else len(ref)):
                ns, result = run(mask, inputs[i % len(ref)])
                if result != ref[i % len(ref)]:
                    raise AssertionError((layer, gpu.gpu, mask, repeat, i))
                if repeat and i >= 8:
                    samples[mask].append(ns)
    hide(0)
    if not measure:
        print("Verified resident projections", layer, gpu.gpu, len(masks), "masks")
        return
    for mask, times in samples.items():
        p95 = sorted(times)[math.ceil(len(times) * .95) - 1]
        print(layer, gpu.gpu, hex(mask), len(times), statistics.median(times) / 1000, p95 / 1000)


def time_stripe(layer, cache, loader, matrix, bias, inputs, references, shared):
    """Time one complete resident router, projection and ordered return per sample."""
    peer = cache.ep_peer
    for count in (1, 2):
        vector = C.c_float * HIDDEN
        source = (vector * count)(*inputs[:count])
        expected = bytes(references)[:C.sizeof(source)]
        result = type(source)()
        before = cache.uploaded + peer.uploaded
        samples = []
        for iteration in range(220):
            C.memset(result, 0xff, C.sizeof(result))
            remote = loader.remote_picks
            start = time.perf_counter_ns()
            cache.decode_rows(loader, layer, matrix, bias, source, count, result, True, True, None)
            elapsed = time.perf_counter_ns() - start
            if (bytes(result) != expected or cache.uploaded + peer.uploaded != before
                    or loader.remote_picks - remote != count * TOP_K // 2):
                raise AssertionError("Invalid resident stripe sample")
            if iteration >= 20:
                samples.append(elapsed)
        p95 = sorted(samples)[math.ceil(len(samples) * .95) - 1]
        print("resident", layer, cache.projections.gpu, count, shared, len(samples),
              statistics.median(samples) / 1000, p95 / 1000)


def cohort_decode(layer, cache, loader, matrix, timed):
    """One local expert union versus consecutive pairs on the same owner."""
    gpu = cache.projections
    lib = gpu.lib
    lib.ifn_small_cuda_pair_routes.argtypes = lib.ifn_small_cuda_route_group.argtypes[:6]
    loader.shared_picks = 0
    weights = (C.c_uint16 * (EXPERTS * HIDDEN)).from_buffer(matrix)
    vector = C.c_float * HIDDEN
    inputs = (vector * 8)()
    for i, row in enumerate(inputs):
        row[i] = 1 + i / 16
        for rank in range(TOP_K):
            weights[((i + 1) * TOP_K + rank) * HIDDEN + i] = 0x3E00 + 24 * rank
    # Irregular sharing close to the captured mean distinct counts.
    # B=4 has 31 distinct across pairs, 29 together. B=8 has 62 and 53.
    irregular = ((), (8,), (9,), (16,), (10, 17), (11, 24), (12, 25), (32, 56))
    mixed = (vector * 8)()
    for i, common in enumerate(irregular):
        mixed[i][8+i] = 1 + i / 16
        for rank, expert in enumerate((*common, *range(8*(i+1), 8*(i+2)-len(common)))):
            weights[expert * HIDDEN + 8+i] = 0x3E00 + 24 * rank
    address = C.addressof(matrix)
    router = gpu.router_address(layer, address)
    cache.budget = 3 << 30
    for width in (4, 8):
        for shared in (0, 2, 8, "mixed"):
            source = mixed if shared == "mixed" else inputs
            cache.close()
            bias = (C.c_float * EXPERTS)() if shared == "mixed" else (C.c_float * EXPERTS)(*([2] * shared))
            result = (vector * width)()

            def run(chunk):
                routes = []
                for i in range(0, width, chunk):
                    routes.extend(cache.decode_rows(loader, layer, address, bias,
                                  C.byref(source, i * C.sizeof(vector)), chunk,
                                  C.byref(result, i * C.sizeof(vector)), False, False, None))
                return routes

            # Force resident work before a failed refill. Retry with cold slots.
            if shared == 2:
                cache.access(loader, layer, 0)
                cache.budget = cache.resident
                try:
                    run(width)
                except RuntimeError as error:
                    if "active expert selection exceeds budget" not in str(error):
                        raise
                else:
                    raise AssertionError("Expected cohort reservation failure")
                finally:
                    cache.budget = 3 << 30
            before = cache.misses
            routes = run(width)
            if shared == "mixed":
                expected = 29 if width == 4 else 53
                distinct = sum(len(set(routes[j].ids) | set(routes[j+1].ids)) for j in range(0, width, 2))
                if distinct != (31 if width == 4 else 62):
                    raise AssertionError("Unexpected irregular pair overlap")
            else:
                expected = shared + (TOP_K - shared) * width
            if len(cache.entries) != expected or cache.misses - before != expected - int(shared == 2):
                raise AssertionError("Unexpected expert upload count")
            for i, route in enumerate(routes):
                ref, scalar = vector(), Route()
                gpu.check(lib.ifn_small_cuda_route_group(
                    gpu.work, layer, router, bias, source[i], C.byref(scalar), None, ref))
                if (scalar.missing or bytes(route.ids) != bytes(scalar.ids)
                        or bytes(route.coefficients) != bytes(scalar.coefficients)
                        or bytes(result[i]) != bytes(ref) or not all(map(math.isfinite, ref))):
                    raise AssertionError((layer, gpu.gpu, width, shared, i))
            if len({bytes(row) for row in result}) != width:
                raise AssertionError("Fixture must distinguish lanes")
            reference = bytes(result)
            uploaded = cache.uploaded
            samples = {2: [], width: []}
            for repeat in range(55 if timed else 1):
                for chunk in ((2, width) if repeat % 2 == 0 else (width, 2)):
                    C.memset(result, 0xff, C.sizeof(result))
                    start = time.perf_counter_ns()
                    run(chunk)
                    elapsed = time.perf_counter_ns() - start
                    if bytes(result) != reference or cache.uploaded != uploaded:
                        raise AssertionError("Warm cohort differs")
                    if repeat >= 5:
                        samples[chunk].append(elapsed)
            if timed:
                for chunk, ns in samples.items():
                    print(layer, gpu.gpu, width, shared, chunk, statistics.median(ns)/1000,
                          sorted(ns)[math.ceil(.95 * len(ns))-1]/1000)
    print("Cohort projections match scalar", layer, gpu.gpu)


def joint_decode(layer, cache, loader, matrix, striped=None, timed=False):
    """Check cold, resident and split pairs against two independent scalar reductions."""
    gpu = cache.projections
    lib = gpu.lib
    lib.ifn_small_cuda_pair_routes.argtypes = lib.ifn_small_cuda_route_group.argtypes[:6]
    if striped:
        striped.projections.lib.ifn_small_cuda_pair_stripe.argtypes = [
            C.c_void_p, *lib.ifn_small_cuda_pair_routes.argtypes, C.POINTER(C.c_uint8)]
        loader.remote_picks = loader.parallel_refills = 0
    bf16 = (C.c_uint16 * (EXPERTS * HIDDEN)).from_buffer(matrix)
    for i in range(2 * TOP_K):
        bf16[i * HIDDEN] = 0x3E00 + 24 * i + (0x8000 if i >= TOP_K else 0)
    vector = C.c_float * HIDDEN
    address = C.addressof(matrix)
    router = gpu.router_address(layer, address)
    loader.shared_picks = 0
    for visit, shared in enumerate((8, 8, 4, 0, 4)):
        bias = (C.c_float * EXPERTS)(*([2] * shared))
        inputs = [vector(1), vector(-0.75)]
        rows = (vector * 2)(*inputs)
        before = loader.shared_picks
        if shared == 4 and len(cache.entries) == TOP_K:
            # One row fits. The peer needs four more slots while resident
            # products are in flight. A failed reservation must drain them.
            budget, cache.budget = cache.budget, cache.resident
            try:
                cache.pair(loader, layer, address, bias, rows, 2)
            except RuntimeError as error:
                if "active expert selection exceeds budget" not in str(error):
                    raise
            else:
                raise AssertionError("Pair unexpectedly fit a single row budget")
            finally:
                cache.budget = budget
        cache.pair(loader, layer, address, bias, rows, 2)
        if loader.shared_picks - before != shared:
            raise AssertionError("Unexpected shared expert count")
        if striped:
            test = (vector * 2)(*inputs)
            other = striped.ep_peer
            if shared == 4 and len(other.entries) == TOP_K // 2:
                budget, other.budget = other.budget, other.resident
                try:
                    striped.pair(loader, layer, address, bias, test, 2, striped=True, parallel=bool(striped.ep_pool))
                except RuntimeError as error:
                    if "active expert selection exceeds budget" not in str(error):
                        raise
                else:
                    raise AssertionError("Expected peer capacity refusal")
                finally:
                    other.budget = budget
            striped.pair(loader, layer, address, bias, test, 2, striped=True, parallel=bool(striped.ep_pool))
            if bytes(test) != bytes(rows) or not loader.remote_picks:
                raise AssertionError("Striped execution differs from joint local")
        for row, original in zip(rows, inputs):
            ref, route = vector(), Route()
            gpu.check(lib.ifn_small_cuda_route_group(
                gpu.work, layer, router, bias, original, C.byref(route), None, ref))
            if route.missing or bytes(row) != bytes(ref) or not math.isfinite(row[0]) or not row[0]:
                raise AssertionError((layer, gpu.gpu, shared, row[0], ref[0]))
            if striped and striped.live is not None:
                result = vector()
                actual = striped.decode_rows(loader, layer, address, bias, original, 1, result,
                                             True, bool(striped.ep_pool), None)[0]
                if (bytes(result) != bytes(ref) or bytes(actual.ids) != bytes(route.ids)
                        or bytes(actual.coefficients) != bytes(route.coefficients)):
                    raise AssertionError("Striped scalar route or ordered sum differs")
        if timed and visit in (1, 3):
            time_stripe(layer, striped, loader, address, bias, inputs, rows, shared)
    if striped and striped.live is not None:
        # Force all-local, all-remote, and mixed routes after retiring both
        # slot tables. Exercise a failed refill before retrying the same row.
        for first, partial in ((0, False), (1, False), (None, False), (None, True)):
            chosen = range(TOP_K) if first is None else range(first, 2 * TOP_K, 2)
            bias = (C.c_float * EXPERTS)()
            for index in chosen:
                bias[index] = 4
                cache.access(loader, layer, index)
            original = vector(0.25)
            ref, route = vector(), Route()
            gpu.check(lib.ifn_small_cuda_route_group(
                gpu.work, layer, router, bias, original, C.byref(route), None, ref))
            if route.missing or list(route.ids) != list(chosen):
                raise AssertionError("Unexpected scalar test route")
            for part in (striped, striped.ep_peer):
                part.close()
                if any(part.live[layer]):
                    raise AssertionError("Stale stripe descriptor")
            result = vector()

            def run():
                striped.decode_rows(loader, layer, address, bias, original, 1, result,
                                    True, bool(striped.ep_pool), None)

            if first is None:
                # Keep one selected hit on each device across a failed
                # mixed refill. Retry must account for every slot once.
                if partial:
                    for part in (striped, striped.ep_peer):
                        part.access(loader, layer, 2 + part.projections.gpu)
                saved = loader.expert

                def fail(index, slot, views):
                    if slot == 1:
                        raise RuntimeError("Injected stripe failure")
                    saved(index, slot, views)

                loader.expert = fail
                try:
                    run()
                except RuntimeError as err:
                    if str(err) != "Injected stripe failure":
                        raise
                else:
                    raise AssertionError("Expected failed scalar refill")
                finally:
                    loader.expert = saved
            run()
            if bytes(result) != bytes(ref):
                raise AssertionError("Scalar stripe retry or single-owner route differs")
            if first is not None:
                # Cover both extremes of the return buffer, zero or all 16
                # slots on the peer, with distinguishable independent rows.
                pair = (vector * 2)(original, vector(0.125))
                expected = type(pair).from_buffer_copy(pair)
                cache.pair(loader, layer, address, bias, expected, 2)
                remote = loader.remote_picks
                striped.pair(loader, layer, address, bias, pair, 2, striped=True,
                             parallel=bool(striped.ep_pool))
                count = 0 if first == gpu.gpu else 2 * TOP_K
                if (bytes(pair) != bytes(expected) or bytes(pair[0]) == bytes(pair[1])
                        or loader.remote_picks - remote != count):
                    raise AssertionError("Single-owner pair return differs")
        # Rotate all nine resident partitions without retiring slots. The
        # exact full-table projection is independent of stripe ordering.
        for even in range(TOP_K + 1):
            ids = sorted([*range(0, 2 * even, 2), *range(1, 2 * (TOP_K - even), 2)])
            bias = (C.c_float * EXPERTS)()
            for index in ids:
                bias[index] = 4
                cache.access(loader, layer, index)
                part = striped if (index & 1) == gpu.gpu else striped.ep_peer
                part.access(loader, layer, index)
            original = vector(0.25)
            ref, route = vector(), Route()
            gpu.check(lib.ifn_small_cuda_route_group(
                gpu.work, layer, router, bias, original, C.byref(route), None, ref))
            # Selection sees only the owner's table. The peer resolves
            # those missing bits after the route has reached the host.
            remote_mask = sum(1 << i for i, expert_id in enumerate(ids) if (expert_id & 1) != gpu.gpu)
            before = striped.misses + striped.ep_peer.misses
            result = vector()
            actual = striped.decode_rows(loader, layer, address, bias, original, 1, result,
                                         True, bool(striped.ep_pool), None)[0]
            if (route.missing or actual.missing != remote_mask or list(actual.ids) != ids
                    or bytes(route.ids) != bytes(actual.ids)
                    or bytes(actual.coefficients) != bytes(route.coefficients) or bytes(result) != bytes(ref)
                    or striped.misses + striped.ep_peer.misses != before):
                raise AssertionError("Resident stripe partition differs")
    if striped and striped.ep_pool and not loader.parallel_refills:
        raise AssertionError("Fixture skipped parallel staging")
    print("Joint expert projections match scalar", layer, gpu.gpu)


def exercise(library, layer, resident=False):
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
        C.memset(weights, pattern if slot < 2 * TOP_K or resident in ("cohort", "time-cohort") else 0, size)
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

        def project(cache, chosen):
            bias = (C.c_float * EXPERTS)()
            for slot in chosen:
                bias[slot] = 1
            rows = type(inputs).from_buffer_copy(inputs)
            cache.prompt(loader, layer, C.addressof(matrix), bias, rows, count)
            if not all(math.isfinite(row[0]) and row[0] for row in rows) or rows[0][0] == rows[-1][0]:
                raise AssertionError("Invalid synthetic projection")
            return bytes(rows)

        if resident in ("cohort", "time-cohort"):
            for device in (0, 1):
                cohort_decode(layer, make(device, decode=True), loader, matrix, resident == "time-cohort")
            return
        timed = resident == "time-parallel"
        if timed:
            resident = "parallel"
        if resident in ("joint", "stripe", "parallel"):
            pool = None
            if resident == "parallel":
                # Distinct immutable backing is required while upload calls overlap.
                sources = [C.create_string_buffer(size) for _ in range(2 * TOP_K)]
                for slot, block in enumerate(sources):
                    C.memset(block, 0x11 * (1 + slot % 5) if nvfp4 else 0x38 + slot % 7, size)

                def resolve(index, slot, views):
                    expert(index, slot, views)
                    for view in views:
                        view.weights = C.addressof(sources[slot])

                loader.expert = resolve
                loader.expert_ram = SimpleNamespace(
                    entries=OrderedDict.fromkeys((layer, i) for i in range(2 * TOP_K)), pinned=set())
                pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
            for device in range(2):
                owner = None
                if resident in ("stripe", "parallel"):
                    owner = make(device, decode=True)
                    owner.bind_stripe(make(1-device, decode=True), pool)
                    if hasattr(owner.projections.lib, "ifn_small_cuda_solo_stripe"):
                        owner.enable_solo_stripe()
                        owner.ep_peer.enable_solo_stripe()
                joint_decode(layer, make(device, decode=True), loader, matrix, owner, timed)
            return
        if resident:
            # Vary router coefficients so swapping projected slots is observable.
            bf16 = (C.c_uint16 * (EXPERTS * HIDDEN)).from_buffer(matrix)
            for slot in range(TOP_K):
                bf16[slot * HIDDEN] = 0x3E00 + 32 * slot
            caches = [make(i, decode=True) for i in range(2)]
            for cache in caches:
                project(cache, range(TOP_K))
            for owner, peer in zip(caches, reversed(caches)):
                resident_decode(layer, owner, peer, matrix, inputs, resident == "time")
            return

        caches = [make(0), make(1)]
        control = make(0, decode=True)
        for owner, peer in zip(caches, reversed(caches)):
            owner.bind_stripe(peer)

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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resident-decode", action="store_const", const="time",
                       help="report layer, owner, remote mask, samples, p50 and p95 microseconds")
    modes.add_argument("--check-resident", dest="resident_decode", action="store_const", const="check",
                       help="exercise the same inputs and masks once for CUDA memory checking")
    modes.add_argument("--check-cohort", dest="resident_decode", action="store_const", const="cohort",
                       help="compare four and eight independent expert rows with scalar projection")
    modes.add_argument("--time-cohort", dest="resident_decode", action="store_const", const="time-cohort",
                       help="resident layer, owner, rows, shared experts, dispatch width, p50 and p95 µs")
    modes.add_argument("--check-joint", dest="resident_decode", action="store_const", const="joint",
                       help="compare two independent expert rows with scalar projection")
    modes.add_argument("--check-stripe", dest="resident_decode", action="store_const", const="stripe",
                       help="compare two-GPU ordered decode with local paired and scalar projections")
    modes.add_argument("--check-parallel", dest="resident_decode", action="store_const", const="parallel",
                       help="also stage dual misses from stable RAM in parallel")
    modes.add_argument("--time-parallel", dest="resident_decode", action="store_const", const="time-parallel",
                       help="resident layer, owner, rows, pair overlap, samples, p50 and p95 microseconds")
    args = parser.parse_args()
    for layer in (0, 40):
        exercise(args.library, layer, args.resident_decode)
