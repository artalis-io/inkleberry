#!/usr/bin/env python3
"""Compare warm expert uploads with preallocated, reusable CUDA destinations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import json
import mmap
from pathlib import Path
import time

from inkling2_small_text import ExpertRAM, PIN, Shards, checkpoint_identity, expert_extents
from inkling2_small_tier_replay import Device, Staging

SLOT_BYTES = 32 << 20


def samples(shards, ram, layers, payload_only=False):
    return [
        [ram.read(*extent) for _, bank in expert_extents(shards, layer, 0)
         for extent in (bank[:2] if payload_only else bank)]
        for layer in layers
    ]


def verify(device, pointer, chunks):
    offset = 0
    for chunk in chunks:
        returned = bytearray(len(chunk))
        device.call("cuMemcpyDtoH_v2", C.addressof(C.c_ubyte.from_buffer(returned)),
                    pointer + offset, len(chunk))
        if returned != chunk:
            raise RuntimeError("Reusable destination bytes differed")
        offset += len(chunk)


def contiguous_sources(cleanup, chunks, split):
    """Page-aligned payload, optionally exposing each original extent as a slice."""
    region = cleanup.enter_context(mmap.mmap(-1, sum(map(len, chunks))))
    parts = []
    for chunk in chunks:
        start = region.tell()
        region.write(chunk)
        if split:
            parts.append(cleanup.enter_context(memoryview(region)[start:region.tell()]))
    return parts if split else [region]


def registered_upload(device, target, source):
    """Time one in-place registration, synchronous H2D and release."""
    address = C.c_void_p(C.addressof(C.c_ubyte.from_buffer(source)))
    device.call("cuMemHostRegister_v2", address, C.c_size_t(len(source)), 0)
    try:
        # Synchronous H2D from registered host memory completes before return.
        device.call("cuMemcpyHtoD_v2", target, address, len(source))
    finally:
        device.call("cuMemHostUnregister", address)


def transfer(plan, rounds, mode, active):
    for iteration in range(rounds):
        for gpu in active:
            device, destinations, inputs, staging = plan[gpu]
            device.activate()
            slot = iteration % 2
            chunks, target = inputs[slot], destinations[slot]
            if mode == "resident":
                staging.submit(target)
            elif mode == "coalesced":
                source = chunks[0].obj
                device.call("cuMemcpyHtoD_v2", target,
                            C.addressof(C.c_ubyte.from_buffer(source)), len(source))
            elif mode == "registered":
                registered_upload(device, target, chunks[0])
            elif mode == "pinned":
                staging.copy(target, chunks)
            else:
                offset = 0
                for chunk in chunks:
                    device.call("cuMemcpyHtoD_v2", target + offset,
                                C.addressof(C.c_ubyte.from_buffer(chunk)), len(chunk))
                    offset += len(chunk)
    for gpu in active:
        device, _, _, staging = plan[gpu]
        device.activate()
        staging.drain()
        device.call("cuCtxSynchronize")


def run_pass(plan, rounds, mode, active, pool=None):
    if mode not in ("pageable", "pinned", "resident", "registered", "coalesced") or rounds < 2:
        raise ValueError("Invalid warm upload pass")
    payload = [0 for _ in plan]
    for gpu in active:
        device, destinations, inputs, staging = plan[gpu]
        device.activate()
        staging.drain()
        staging.next = 0
        for slot, chunks in enumerate(inputs):
            size = sum(map(len, chunks))
            payload[gpu] += size * ((rounds + 1 - slot) // 2)
            device.call("cuMemsetD8_v2", destinations[slot], 0, size)
            if mode == "resident":
                staging.pack(slot, chunks)
        device.call("cuCtxSynchronize")
    start = time.monotonic()
    if pool:
        futures = [pool.submit(transfer, plan, rounds, mode, (gpu,)) for gpu in active]
        for future in futures:
            future.result()
    else:
        transfer(plan, rounds, mode, active)
    seconds = time.monotonic() - start
    for gpu in active:
        device, destinations, inputs, _ = plan[gpu]
        device.activate()
        for pointer, chunks in zip(destinations, inputs, strict=True):
            verify(device, pointer, chunks)
    return dict(mode=mode, gpus=active, parallel=bool(pool), seconds=seconds,
                payload_bytes=payload, gib_s=sum(payload) / (seconds * (1 << 30)))


def run(args):
    if args.rounds < 2:
        raise ValueError("Require at least two uploads per pass")
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Expected the pinned, unchanged checkpoint verification receipt")
    shards = Shards(args.model)
    with ExitStack() as cleanup:
        ram = ExpertRAM(0)
        cleanup.callback(ram.files.close)
        plan = []
        for gpu, layers in enumerate(((0, 23), (24, 40))):
            inputs = samples(shards, ram, layers, args.coalescing)
            if any(sum(map(len, chunks)) > SLOT_BYTES for chunks in inputs):
                raise ValueError("Expert sample exceeds destination size")
            if args.registration or args.coalescing:
                inputs = [contiguous_sources(cleanup, chunks, args.coalescing) for chunks in inputs]
            device = Device(gpu)
            cleanup.callback(device.close)
            destinations = []
            for _ in range(2):
                pointer = C.c_uint64()
                device.call("cuMemAlloc_v2", C.byref(pointer), SLOT_BYTES)
                destinations.append(pointer.value)
            staging = Staging(device, cleanup, SLOT_BYTES)
            plan.append((device, destinations, inputs, staging))
        readings = []
        if args.parallel:
            # One submission worker per device, joined before context cleanup.
            pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=len(plan)))
            candidates = ("registered", "resident") if args.registration else ("pinned", "resident")
            if args.coalescing:
                candidates = ("coalesced",)
            for mode in ("pageable", *candidates):
                run_pass(plan, 4, mode, (0, 1), pool)
            for candidate in candidates:
                for trial in range(6):
                    for mode in ("pageable", candidate, "pageable"):
                        readings.append(dict(candidate=candidate, trial=trial,
                                             **run_pass(plan, args.rounds, mode, (0, 1), pool)))
        else:
            for mode in ("pageable", "pinned"):
                run_pass(plan, 4, mode, (0, 1))
            for active in ((0,), (1,), (0, 1)):
                for mode in ("pageable", "pinned", "pinned", "pageable"):
                    readings.append(run_pass(plan, args.rounds, mode, active))
        if checkpoint_identity(args.model) != identity:
            raise RuntimeError("Checkpoint changed during benchmark")
        with args.output.open("x") as output:
            json.dump(dict(rounds=args.rounds, slot_bytes=SLOT_BYTES,
                           sample_bytes=[[sum(map(len, x)) for x in p[2]] for p in plan],
                           passes=readings), output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=512)
    parser.add_argument("--parallel", action="store_true",
                        help="Measure dual submission and already-pinned sources against pageable controls")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--registration", action="store_true",
                            help="Compare in-place registration with contiguous pageable and pre-pinned uploads")
    experiment.add_argument("--coalescing", action="store_true",
                            help="Compare four pageable transfers with one from the same address range")
    args = parser.parse_args()
    if (args.registration or args.coalescing) and not args.parallel:
        parser.error("Both placement experiments require --parallel")
    run(args)
