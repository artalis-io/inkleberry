#!/usr/bin/env python3
"""Measure Small's three storage tiers by replaying qualified expert routes."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
import ctypes as C
import json
from pathlib import Path
import sys
import time

from inkling2_small_text import ExpertRAM, Shards, expert_extents, checkpoint_identity, host_memory, PIN
from analyze_small_routes import schedule, trace_cases


class Device:
    def __init__(self, index):
        self.lib = C.CDLL("libcuda.so.1")
        self.lib.cuInit.argtypes = [C.c_uint]
        self.lib.cuDeviceGet.argtypes = [C.POINTER(C.c_int), C.c_int]
        self.lib.cuCtxCreate_v2.argtypes = [C.POINTER(C.c_void_p), C.c_uint, C.c_int]
        self.lib.cuCtxSetCurrent.argtypes = [C.c_void_p]
        self.lib.cuCtxDestroy_v2.argtypes = [C.c_void_p]
        self.lib.cuMemGetInfo_v2.argtypes = [C.POINTER(C.c_size_t)] * 2
        self.lib.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
        self.lib.cuMemsetD8_v2.argtypes = [C.c_uint64, C.c_ubyte, C.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [C.c_uint64]
        self.lib.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
        self.lib.cuMemHostAlloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint]
        self.lib.cuMemFreeHost.argtypes = [C.c_void_p]
        self.lib.cuStreamCreate.argtypes = [C.POINTER(C.c_void_p), C.c_uint]
        self.lib.cuStreamSynchronize.argtypes = [C.c_void_p]
        self.lib.cuStreamDestroy_v2.argtypes = [C.c_void_p]
        self.lib.cuMemcpyHtoDAsync_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t, C.c_void_p]
        self.call("cuInit", 0)
        device = C.c_int()
        self.call("cuDeviceGet", C.byref(device), index)
        self.context = C.c_void_p()
        self.call("cuCtxCreate_v2", C.byref(self.context), 0, device)

    def call(self, operation, *args):
        status = getattr(self.lib, operation)(*args)
        if status:
            raise RuntimeError(f"{operation}: CUDA error {status}")

    def activate(self):
        self.call("cuCtxSetCurrent", self.context)

    def info(self):
        free, total = C.c_size_t(), C.c_size_t()
        self.call("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        return free.value, total.value

    def close(self):
        self.call("cuCtxDestroy_v2", self.context)


class Staging:
    """Two pinned slots and two copy streams, owned by one device context."""

    def __init__(self, device, cleanup, slot_bytes):
        self.device = device
        self.slot_bytes = slot_bytes
        self.slots = []
        self.packed_bytes = [0, 0]
        self.next = 0
        self.wait_seconds = 0.0
        self.waits = 0
        cleanup.callback(self.close)
        for _ in range(2):
            host, stream = C.c_void_p(), C.c_void_p()
            device.call("cuMemHostAlloc", C.byref(host), slot_bytes, 0)
            slot = [host, stream, None]
            self.slots.append(slot)
            device.call("cuStreamCreate", C.byref(stream), 1)

    def wait(self, slot):
        if slot[2] is not None:
            start = time.monotonic()
            self.device.call("cuStreamSynchronize", slot[1])
            self.wait_seconds += time.monotonic() - start
            self.waits += 1
            slot[2] = None

    def wait_for(self, pointer):
        for slot in self.slots:
            if slot[2] == pointer:
                self.wait(slot)

    def pack(self, index, chunks):
        size = sum(map(len, chunks))
        if not 0 < size <= self.slot_bytes:
            raise RuntimeError(f"Expert payload {size} exceeds pinned slot {self.slot_bytes}")
        slot = self.slots[index]
        self.wait(slot)
        self.packed_bytes[index] = 0
        offset = 0
        for chunk in chunks:
            C.memmove(slot[0].value + offset, C.addressof(C.c_ubyte.from_buffer(chunk)), len(chunk))
            offset += len(chunk)
        self.packed_bytes[index] = size

    def copy(self, pointer, chunks):
        self.pack(self.next, chunks)
        self.submit(pointer)

    def submit(self, pointer):
        size = self.packed_bytes[self.next]
        if not size:
            raise RuntimeError("Pinned slot has no payload")
        slot = self.slots[self.next]
        self.wait(slot)
        self.device.call("cuMemcpyHtoDAsync_v2", pointer, slot[0], size, slot[1])
        slot[2] = pointer
        self.next = (self.next + 1) % len(self.slots)

    def drain(self):
        for slot in self.slots:
            self.wait(slot)

    def close(self):
        self.device.activate()
        self.drain()
        for host, stream, _ in self.slots:
            if stream.value:
                self.device.call("cuStreamDestroy_v2", stream)
            self.device.call("cuMemFreeHost", host)


class VRAM:
    def __init__(self, device, budget, reserve):
        self.device = device
        self.budget = budget
        self.reserve = reserve
        self.entries = OrderedDict()
        self.resident = self.peak = self.hits = self.evictions = self.transferred = 0
        self.transfer_seconds = 0.0
        self.checked_formats = set()
        self.staging = None

    def hit(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            return True
        return False

    def evict(self):
        _, (pointer, size) = self.entries.popitem(last=False)
        if self.staging is not None:
            self.staging.wait_for(pointer)
        self.device.call("cuMemFree_v2", pointer)
        self.resident -= size
        self.evictions += 1

    def insert(self, key, chunks):
        size = sum(map(len, chunks))
        # CUDA allocation granularity is separate from payload accounting.
        # Keep a guard above the operator's reserve before every allocation.
        required_free = self.reserve + size + (2 << 20)
        while self.resident + size > self.budget or self.device.info()[0] < required_free:
            if not self.entries:
                raise RuntimeError("Insufficient device headroom for one expert")
            self.evict()
        pointer = C.c_uint64()
        self.device.call("cuMemAlloc_v2", C.byref(pointer), size)
        try:
            started = time.monotonic()
            if self.staging is not None:
                self.staging.copy(pointer.value, chunks)
            else:
                offset = 0
                for chunk in chunks:
                    self.device.call("cuMemcpyHtoD_v2", pointer.value + offset,
                                     C.addressof(C.c_ubyte.from_buffer(chunk)), len(chunk))
                    offset += len(chunk)
            self.transfer_seconds += time.monotonic() - started
            self.transferred += size
            precision = "nvfp4" if key[0] < 40 else "mxfp8"
            if precision not in self.checked_formats:
                if self.staging is not None:
                    self.staging.wait_for(pointer.value)
                offset = 0
                for chunk in chunks:
                    returned = bytearray(len(chunk))
                    self.device.call("cuMemcpyDtoH_v2", C.addressof(C.c_ubyte.from_buffer(returned)),
                                     pointer.value + offset, len(chunk))
                    if returned != chunk:
                        raise RuntimeError(f"{precision} device round trip differed")
                    offset += len(chunk)
                self.checked_formats.add(precision)
        except BaseException:
            if self.staging is not None:
                self.staging.wait_for(pointer.value)
            self.device.call("cuMemFree_v2", pointer)
            raise
        self.entries[key] = (pointer.value, size)
        self.resident += size
        self.peak = max(self.peak, self.resident)


def run(args):
    units = 1 << 20
    host, reserve = args.ram_mib * units, args.reserve_mib * units
    staging_bytes = args.staging_mib * units
    gpu_budgets = [(args.gpu, args.vram_mib)]
    if args.second_gpu is not None:
        second_budget = args.vram_mib if args.second_vram_mib is None else args.second_vram_mib
        gpu_budgets.append((args.second_gpu, second_budget))
    elif args.second_vram_mib is not None:
        raise ValueError("--second-vram-mib requires --second-gpu")
    gpu_ids = {gpu for gpu, _ in gpu_budgets}
    if len(gpu_ids) != len(gpu_budgets) or min(gpu_ids) < 0:
        raise ValueError("Select distinct, nonnegative CUDA device indices")
    if min(budget for _, budget in gpu_budgets) <= 0 or host < 0 or reserve < 256 * units:
        raise ValueError("Require positive VRAM budgets, nonnegative RAM, and 256 MiB device reserve")
    if args.staging_mib < 0:
        raise ValueError("--staging-mib must be nonnegative")
    if host + 2 * len(gpu_budgets) * staging_bytes > host_memory():
        raise ValueError("Host cache and staging budgets exceed available RAM")
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Expected the pinned, unchanged checkpoint verification receipt")
    cases = {}
    for directory in args.trace:
        manifest = json.loads((directory / "manifest.json").read_text())
        if any(manifest[name] != PIN[name] for name in ("checkpoint", "revision", "sha256")):
            raise ValueError("Trace checkpoint differs from the backing files")
        for name, positions in trace_cases(directory):
            if name in cases:
                raise ValueError(f"Duplicate trace case: {name}")
            cases[name] = positions
    shards = Shards(args.model)
    with ExitStack() as cleanup:
        ram = ExpertRAM(host)
        cleanup.callback(ram.files.close)
        devices, caches, reports = [], [], []
        for gpu, budget_mib in gpu_budgets:
            requested = budget_mib * units
            device = Device(gpu)
            cleanup.callback(device.close)
            devices.append(device)
            initial_free, total = device.info()
            budget = min(requested, initial_free - reserve)
            if budget < 64 * units:
                raise ValueError(f"GPU {gpu} lacks VRAM after reserve")
            cache = VRAM(device, budget, reserve)
            if staging_bytes:
                cache.staging = Staging(device, cleanup, staging_bytes)
            caches.append(cache)
            reports.append(dict(gpu=gpu, device_total_bytes=total,
                                device_initial_free_bytes=initial_free,
                                requested_vram_bytes=requested, vram_payload_budget_bytes=budget,
                                reserved_bytes=reserve))
        active = None
        timings = []
        started = time.monotonic()
        for phase, experts in schedule(cases, args.order):
            step = time.monotonic()
            for key in experts:
                layer, expert = key
                owner = int(len(devices) == 2 and layer >= args.layer_cut)
                vram = caches[owner]
                if vram.hit(key):
                    # Independent device caches can outlive a copy in shared RAM.
                    # Retouch only a copy that is still in the host tier.
                    if key in ram.entries:
                        ram.entries.move_to_end(key)
                    continue
                extents = [extent for _, bank in expert_extents(shards, layer, expert)
                           for extent in bank]
                size = sum(extent[2] for extent in extents)
                chunks = ram.get(key, size, lambda: [ram.read(*extent) for extent in extents])
                if owner != active:
                    devices[owner].activate()
                    active = owner
                vram.insert(key, chunks)
            timings.append(dict(phase=phase, seconds=time.monotonic() - step))
        for cache in caches:
            if cache.staging is not None:
                cache.device.activate()
                cache.staging.drain()
        formats = set().union(*(cache.checked_formats for cache in caches))
        if formats != {"nvfp4", "mxfp8"}:
            raise RuntimeError("Expected round-trip checks for both expert formats")
        if checkpoint_identity(args.model) != identity:
            raise RuntimeError("Checkpoint changed during replay")
        for record, cache in zip(reports, caches):
            record.update(vram_peak_payload_bytes=cache.peak, vram_hits=cache.hits,
                          vram_evictions=cache.evictions, host_to_device_bytes=cache.transferred,
                          host_to_device_seconds=cache.transfer_seconds,
                          roundtrip_formats=sorted(cache.checked_formats))
            if cache.staging is not None:
                record.update(pinned_staging_bytes=2 * staging_bytes,
                              staging_wait_seconds=cache.staging.wait_seconds,
                              staging_waits=cache.staging.waits)
        report = (dict(reports[0]) if len(reports) == 1
                  else dict(devices=reports, layer_cut=args.layer_cut))
        report.update(order=args.order, ram=ram.report(), positions=timings,
                      position_timing=("enqueue_and_backpressure" if staging_bytes else "copy_api"),
                      elapsed_seconds=time.monotonic() - started)
        with args.output.open("x") as target:
            json.dump(report, target, indent=2)
            target.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--second-gpu", type=int)
    parser.add_argument("--layer-cut", type=int, choices=range(6, 48, 6), default=24)
    parser.add_argument("--vram-mib", type=int, required=True, help="first GPU expert budget")
    parser.add_argument("--second-vram-mib", type=int, help="second GPU override, defaults to --vram-mib")
    parser.add_argument("--ram-mib", type=int, required=True, help="shared host expert budget; zero disables retention")
    parser.add_argument("--staging-mib", type=int, default=0,
                        help="MiB per pinned slot; two slots per GPU, zero uses pageable copies")
    parser.add_argument("--reserve-mib", type=int, default=2048)
    parser.add_argument("--order", choices=("serial", "interleaved"), default="interleaved")
    run(parser.parse_args())
