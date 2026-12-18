#!/usr/bin/env python3
"""Measure one-group Small expert lookahead with actual pinned checkpoint payloads."""

import argparse
from contextlib import ExitStack
import ctypes as C
import json
import math
from pathlib import Path
import time

from inkling2_small_text import (
    CudaProjections, ExpertRAM, HIDDEN, Loader, PIN, Shards, TOP_K, View, checkpoint_identity,
)

Vector = C.c_float * HIDDEN


def schedule(misses, overlap, submit, wait, project):
    """Use one DMA stream and two scratch slots. Each project returns synchronously."""
    pending = iter(misses)
    current = next(pending, None)
    if overlap and current is not None:
        submit(current)
    for expert in range(TOP_K):
        if expert == current:
            if not overlap:
                submit(current)
            wait()
            current = next(pending, None)
            if overlap and current is not None:
                submit(current)
        project(expert)


def measure(gpu, runtime, loader, layer, rounds):
    source = Vector(*(math.sin(i * 0.125) for i in range(HIDDEN)))
    references = (Vector * TOP_K)()
    outputs = ((Vector * TOP_K) * rounds)()
    # No eviction is allowed while the copy stream borrows pinned sources.
    banks = []
    loader.layer_index = layer
    for expert in range(TOP_K):
        views = (View * 2)()
        loader.expert(layer, expert, views)
        gpu.project(views, source, references[expert])
        address, size = loader.expert_ram.pinned[layer, expert]
        offsets = [p - address for v in views for p in (v.weights, v.scales)]
        banks.append((address, size, offsets, gpu.factors(views), views[0].nvfp4))
    if len(set(map(bytes, references))) != TOP_K or not all(
            math.isfinite(x) for vector in references for x in vector):
        raise RuntimeError("Need distinct finite reference projections")

    with ExitStack() as cleanup:
        check = gpu.check
        stream = C.c_void_p()
        check(runtime.cudaStreamCreateWithFlags(C.byref(stream), 1))
        cleanup.callback(lambda: check(runtime.cudaStreamDestroy(stream)))
        slots = []
        slot_bytes = max(b[1] for b in banks)
        for _ in range(TOP_K + 2):
            ptr = C.c_void_p()
            check(runtime.cudaMalloc(C.byref(ptr), C.c_size_t(slot_bytes)))
            cleanup.callback(lambda p=ptr: check(runtime.cudaFree(p)))
            slots.append(ptr.value)

        def wait():
            check(runtime.cudaStreamSynchronize(stream))

        cleanup.callback(wait)

        def upload(i, target):
            address, size = banks[i][:2]
            check(runtime.cudaMemcpyAsync(C.c_void_p(target), C.c_void_p(address),
                                          C.c_size_t(size), 1, stream))

        for i in range(TOP_K):
            upload(i, slots[i])
        wait()
        results = []
        for misses in ((0,), (7,), (0, 4), (0, 2, 4, 6), tuple(range(TOP_K))):
            targets = slots[:TOP_K]
            for index, i in enumerate(misses):
                targets[i] = slots[TOP_K + index % 2]

            def submit(i):
                upload(i, targets[i])

            def project(i):
                _, _, offsets, factors, nvfp4 = banks[i]
                up, us, down, ds = [targets[i] + offset for offset in offsets]
                check(gpu.lib.ifn_small_cuda_expert_resident(
                    gpu.work, up, us, factors[0], down, ds, factors[1], nvfp4, source, group[i]))

            for trial in range(-1, 6):
                for overlap in (False, True, False):
                    # Poison both destinations before each pass so missing copies fail.
                    for ptr in slots[TOP_K:]:
                        check(runtime.cudaMemsetAsync(C.c_void_p(ptr), 0, C.c_size_t(slot_bytes), stream))
                    wait()
                    C.memset(outputs, 0, C.sizeof(outputs))
                    start = time.monotonic_ns()
                    for group in outputs:
                        schedule(misses, overlap, submit, wait, project)
                    elapsed = time.monotonic_ns() - start
                    if bytes(outputs) != bytes(references) * rounds:
                        raise RuntimeError(f"Projection mismatch at layer {layer}, misses {misses}")
                    if trial >= 0:
                        results.append(dict(layer=layer, misses=misses, trial=trial, overlap=overlap,
                                            bytes_per_group=sum(banks[i][1] for i in misses),
                                            group_us=elapsed / (1000 * rounds)))
        return results


def run(args):
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Checkpoint verification receipt mismatch")
    runtime = C.CDLL(str(args.runtime))
    with ExitStack() as cleanup:
        gpu = CudaProjections(args.library, args.gpu, cleanup)
        gpu.check(runtime.cudaSetDevice(args.gpu))
        ram = ExpertRAM(512 << 20, 512 << 20, gpu)
        cleanup.callback(ram.files.close)
        loader = Loader(Shards(args.model), None, ram)
        cleanup.callback(loader.layer_files.close)
        rows = []
        for layer in (0, 40):
            rows.extend(measure(gpu, runtime, loader, layer, args.rounds))
        if identity != checkpoint_identity(args.model):
            raise RuntimeError("Checkpoint changed during probe")
        with args.output.open("x") as output:
            json.dump(dict(gpu=args.gpu, rounds=args.rounds, passes=rows), output, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "library", "runtime", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=64)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Require at least one group per pass")
    run(args)
