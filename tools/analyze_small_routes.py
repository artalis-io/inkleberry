#!/usr/bin/env python3
"""Replay Small expert routes through illustrative byte-bounded LRU caches."""

import argparse
from collections import OrderedDict
from itertools import zip_longest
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
    def __init__(self, budget, payload=expert_bytes):
        self.payload = payload
        self.budget = budget
        self.entries = OrderedDict()
        self.bytes = self.hits = self.miss_bytes = self.evictions = 0

    def access(self, expert, on_evict=None):
        if expert in self.entries:
            self.entries.move_to_end(expert)
            self.hits += 1
            return
        size = self.payload(expert[0])
        self.miss_bytes += size
        if size > self.budget:
            return
        while self.bytes + size > self.budget:
            victim, evicted = self.entries.popitem(last=False)
            if on_evict is not None:
                on_evict(victim)
            self.bytes -= evicted
            self.evictions += 1
        self.entries[expert] = size
        self.bytes += size


def trace_cases(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["mode"] != "teacher-forced-routing":
        raise ValueError("Expected a complete teacher-forced routing trace")
    with (directory / "routes.jsonl").open() as source:
        for case, phases in manifest["cases"].items():
            positions = []
            position = 0
            for phase in ("prompt", "continuation"):
                for token in phases[phase]:
                    row = json.loads(next(source, "null"))
                    if (not row or (row["case"], row["phase"], row["position"], row["token"])
                            != (case, phase, position, token) or len(row["layers"]) != 48):
                        raise ValueError(f"{case} position {position}: missing or mismatched route")
                    experts_at_position = []
                    for layer, route in enumerate(row["layers"]):
                        experts = route["experts"]
                        if (route["layer"] != layer or len(experts) != 8 or len(set(experts)) != 8
                                or any(type(e) is not int or not 0 <= e < 384 for e in experts)):
                            raise ValueError(f"{case} position {position} layer {layer}: invalid route")
                        experts_at_position.extend((layer, expert) for expert in experts)
                    positions.append((phase, experts_at_position))
                    position += 1
            yield case, positions
        if next(source, None) is not None:
            raise ValueError("Unexpected trailing routing records")


def schedule(cases, order):
    if order == "interleaved":
        for active in zip_longest(*cases.values()):
            yield from (row for row in active if row is not None)
    else:
        for case in cases.values():
            yield from case


class Reuse:
    """Track bytes of distinct experts touched since each expert's last access."""

    def __init__(self, count):
        self.tree = [0] * (count + 1)
        self.last = {}
        self.distances = []
        self.position = self.active_bytes = 0

    def update(self, index, delta):
        while index < len(self.tree):
            self.tree[index] += delta
            index += index & -index

    def access(self, expert, size):
        self.position += 1
        previous = self.last.get(expert)
        if previous is not None:
            prefix = 0
            index = previous
            while index:
                prefix += self.tree[index]
                index -= index & -index
            self.distances.append(self.active_bytes - prefix)
            self.update(previous, -size)
        else:
            self.active_bytes += size
        self.last[expert] = self.position
        self.update(self.position, size)

    def report(self):
        ordered = sorted(self.distances)
        return {
            "cold_accesses": len(self.last),
            "reused_accesses": len(ordered),
            "intervening_distinct_bytes": {
                f"p{p}": ordered[(len(ordered) * p - 1) // 100] if ordered else None
                for p in (50, 90, 99)
            },
        }


def replay(cases, order, vram, ram):
    positions = sum(map(len, cases.values()))
    reuse = Reuse(sum(len(experts) for rows in cases.values() for _, experts in rows))
    caches = {budget: Cache(budget * GIB) for budget in set(vram + ram)}
    phase_positions = {"prompt": 0, "continuation": 0}
    phase_misses = {budget: dict.fromkeys(phase_positions, 0) for budget in caches}
    uncached_bytes = 0
    for phase, experts in schedule(cases, order):
        phase_positions[phase] += 1
        before = {budget: cache.miss_bytes for budget, cache in caches.items()}
        for expert in experts:
            size = expert_bytes(expert[0])
            reuse.access(expert, size)
            uncached_bytes += size
            for cache in caches.values():
                cache.access(expert)
        for budget, cache in caches.items():
            phase_misses[budget][phase] += cache.miss_bytes - before[budget]
    count = reuse.position
    return {
        "order": order,
        "positions": positions,
        "positions_by_phase": phase_positions,
        "accesses": count,
        "distinct_experts": len(reuse.last),
        "distinct_expert_bytes": reuse.active_bytes,
        "uncached_expert_bytes": uncached_bytes,
        "reuse": reuse.report(),
        "simulations": [
            {"vram_gib": gpu, "ram_gib": host,
             "vram_hits": caches[gpu].hits, "ram_hits_including_vram": caches[host].hits,
             "vram_hit_rate": caches[gpu].hits / count,
             "ram_hit_rate_including_vram": caches[host].hits / count,
             "ram_hit_rate_on_vram_miss": (
                 (caches[host].hits - caches[gpu].hits) / (count - caches[gpu].hits)
                 if count > caches[gpu].hits else None
             ),
             "host_to_device_payload_bytes": caches[gpu].miss_bytes,
             "ssd_payload_bytes": caches[host].miss_bytes,
             "ssd_reread_payload_bytes": caches[host].miss_bytes - reuse.active_bytes,
             "ssd_payload_bytes_per_token": caches[host].miss_bytes / positions,
             "ssd_payload_bytes_per_token_by_phase": {
                 phase: phase_misses[host][phase] / tokens
                 for phase, tokens in phase_positions.items() if tokens
             }}
            for gpu in vram for host in ram if gpu <= host
        ],
    }


def load_cases(directories):
    cases = {}
    identity = None
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        model = (manifest["checkpoint"], manifest["revision"], manifest["sha256"],
                 manifest.get("profile", "cpu-scalar-fp32-v1"))
        if identity is not None and identity != model:
            raise ValueError("All trace manifests must identify the same checkpoint and CPU profile")
        identity = model
        for name, positions in trace_cases(directory):
            if name in cases or not positions:
                raise ValueError(f"Duplicate or empty case: {name}")
            cases[name] = positions
    if not cases:
        raise ValueError("No completed trace cases")
    return cases, identity

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--order", choices=("serial", "interleaved", "both"), default="serial")
    parser.add_argument("--vram-gib", type=int, nargs="+", default=[8, 24, 48])
    parser.add_argument("--ram-gib", type=int, nargs="+", default=[48, 96, 192, 256])
    args = parser.parse_args()
    if min(args.vram_gib + args.ram_gib) < 0:
        parser.error("Cache budgets must be nonnegative")
    if min(args.vram_gib) > max(args.ram_gib):
        parser.error("At least one RAM budget must be at least as large as a VRAM budget")
    try:
        cases, identity = load_cases(args.trace)
    except ValueError as error:
        parser.error(str(error))
    orders = ("serial", "interleaved") if args.order == "both" else (args.order,)
    results = [replay(cases, order, args.vram_gib, args.ram_gib) for order in orders]
    for result in results:
        result["profile"] = identity[-1]
        result["cases"] = {name: {
            "prompt_positions": sum(phase == "prompt" for phase, _ in rows),
            "continuation_positions": sum(phase == "continuation" for phase, _ in rows),
        } for name, rows in cases.items()}
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
