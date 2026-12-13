#!/usr/bin/env python3
"""Compare warm expert uploads with preallocated, reusable CUDA destinations."""

import argparse
from contextlib import ExitStack
import ctypes as C
import json
from pathlib import Path
import time

from inkling2_small_text import ExpertRAM, PIN, Shards, checkpoint_identity, expert_extents
from inkling2_small_tier_replay import Device, Staging

SLOT_BYTES = 32 << 20


def samples(shards, ram, layers):
    return [
        [ram.read(*extent) for _, bank in expert_extents(shards, layer, 0) for extent in bank]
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


def run_pass(plan, rounds, staged, active):
    last = [{} for _ in plan]
    payload = [0 for _ in plan]
    start = time.monotonic()
    for iteration in range(rounds):
        for gpu in active:
            device, destinations, inputs, staging = plan[gpu]
            device.activate()
            chunks = inputs[iteration % len(inputs)]
            slot = staging.next if staged else iteration % 2
            target = destinations[slot]
            if staged:
                staging.copy(target, chunks)
            else:
                offset = 0
                for chunk in chunks:
                    device.call("cuMemcpyHtoD_v2", target + offset,
                                C.addressof(C.c_ubyte.from_buffer(chunk)), len(chunk))
                    offset += len(chunk)
            last[gpu][slot] = chunks
            payload[gpu] += sum(map(len, chunks))
    for gpu in active:
        device, _, _, staging = plan[gpu]
        device.activate()
        if staged:
            staging.drain()
        else:
            device.call("cuCtxSynchronize")
    seconds = time.monotonic() - start
    for gpu in active:
        device, destinations, _, _ = plan[gpu]
        device.activate()
        for slot, chunks in last[gpu].items():
            verify(device, destinations[slot], chunks)
    return dict(seconds=seconds, payload_bytes=payload, gib_s=sum(payload) / (seconds * (1 << 30)))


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
            inputs = samples(shards, ram, layers)
            if any(sum(map(len, chunks)) > SLOT_BYTES for chunks in inputs):
                raise ValueError("Expert sample exceeds destination size")
            device = Device(gpu)
            cleanup.callback(device.close)
            destinations = []
            for _ in range(2):
                pointer = C.c_uint64()
                device.call("cuMemAlloc_v2", C.byref(pointer), SLOT_BYTES)
                destinations.append(pointer.value)
            staging = Staging(device, cleanup, SLOT_BYTES)
            plan.append((device, destinations, inputs, staging))
        for mode in (False, True):
            run_pass(plan, 4, mode, (0, 1))
        readings = []
        for active in ((0,), (1,), (0, 1)):
            for mode in (False, True, True, False):
                readings.append(dict(mode="pinned" if mode else "pageable", gpus=active,
                                     **run_pass(plan, args.rounds, mode, active)))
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
    run(parser.parse_args())
