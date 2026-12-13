#!/usr/bin/env python3
"""Replay Small expert routes through illustrative byte-bounded LRU caches."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path

GIB = 1 << 30
EXPERT_ELEMENTS = 4608 * (4608 + 2304)


def expert_bytes(layer):
    if layer < 40:
        # Two NVFP4 banks, one byte of scale per 16 elements, two FP32 amax values.
        return EXPERT_ELEMENTS // 2 + EXPERT_ELEMENTS // 16 + 8
    return EXPERT_ELEMENTS + EXPERT_ELEMENTS // 32


class Cache:
    def __init__(self, budget):
        self.budget = budget
        self.entries = OrderedDict()
        self.bytes = self.hits = self.miss_bytes = 0

    def access(self, expert):
        if expert in self.entries:
            self.entries.move_to_end(expert)
            self.hits += 1
            return
        size = expert_bytes(expert[0])
        self.miss_bytes += size
        if size > self.budget:
            return
        while self.bytes + size > self.budget:
            _, evicted = self.entries.popitem(last=False)
            self.bytes -= evicted
        self.entries[expert] = size
        self.bytes += size


def accesses(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["mode"] != "teacher-forced-routing":
        raise ValueError("Expected a complete teacher-forced routing trace")
    with (directory / "routes.jsonl").open() as source:
        for case, phases in manifest["cases"].items():
            position = 0
            for phase in ("prompt", "continuation"):
                for token in phases[phase]:
                    row = json.loads(next(source, "null"))
                    if (not row or (row["case"], row["phase"], row["position"], row["token"])
                            != (case, phase, position, token) or len(row["layers"]) != 48):
                        raise ValueError(f"{case} position {position}: missing or mismatched route")
                    for layer, route in enumerate(row["layers"]):
                        experts = route["experts"]
                        if (route["layer"] != layer or len(experts) != 8 or len(set(experts)) != 8
                                or any(type(e) is not int or not 0 <= e < 384 for e in experts)):
                            raise ValueError(f"{case} position {position} layer {layer}: invalid route")
                        yield from ((layer, expert) for expert in experts)
                    position += 1
        if next(source, None) is not None:
            raise ValueError("Unexpected trailing routing records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--vram-gib", type=int, nargs="+", default=[8, 24, 48])
    parser.add_argument("--ram-gib", type=int, nargs="+", default=[48, 96, 192])
    args = parser.parse_args()
    if min(args.vram_gib + args.ram_gib) < 0:
        parser.error("Cache budgets must be nonnegative")
    caches = {budget: Cache(budget * GIB) for budget in set(args.vram_gib + args.ram_gib)}
    unique = set()
    count = uncached_bytes = 0
    for expert in accesses(args.trace):
        unique.add(expert)
        count += 1
        uncached_bytes += expert_bytes(expert[0])
        for cache in caches.values():
            cache.access(expert)
    print(json.dumps({
        "accesses": count,
        "distinct_experts": len(unique),
        "distinct_expert_bytes": sum(expert_bytes(layer) for layer, _ in unique),
        "uncached_expert_bytes": uncached_bytes,
        "simulations": [
            {"vram_gib": gpu, "ram_gib": ram,
             "vram_hits": caches[gpu].hits, "ram_hits_including_vram": caches[ram].hits,
             "host_to_device_payload_bytes": caches[gpu].miss_bytes,
             "ssd_payload_bytes": caches[ram].miss_bytes}
            for gpu in args.vram_gib for ram in args.ram_gib if gpu <= ram
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
