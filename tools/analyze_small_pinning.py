#!/usr/bin/env python3
"""Estimate the fraction of Small upload bytes a bounded pinned RAM tier could serve."""

import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_routes import Cache, GIB, load_cases, schedule
from inkling2_small_blocks import resident_bytes


def select_sources(misses, budget):
    """Prioritize transfers per byte of pinned capacity. Break ties by expert ID."""
    selected = set()
    for key in sorted(misses, key=lambda k: (-misses[k], k)):
        size = resident_bytes(key[0])
        if size <= budget:
            selected.add(key)
            budget -= size
    return selected


def coverage(training, holdout, vram, pinned, cut=24, *, order="interleaved",
             eviction_threshold=1):
    """One pass for profiling followed by unseen requests on the same LRUs."""
    if min(vram, pinned) < 0 or cut not in range(6, 48, 6):
        raise ValueError("Invalid cache geometry")
    if order not in ("interleaved", "sequential") or eviction_threshold < 1:
        raise ValueError("Invalid pinning policy")
    devices = [Cache(vram, resident_bytes) for _ in range(2)]
    # Admission only observes past GPU evictions. Keep the two devices independent.
    evictions = Counter()
    first = [set(), set()]
    first_bytes = [0, 0]
    retired = [Cache(pinned, resident_bytes) for _ in range(2)]
    misses = [Counter(), Counter()]
    sources = [set(), set()]
    result = {}
    for name, cases in (("training", training), ("holdout", holdout)):
        if name == "holdout":
            sources = [select_sources(m, pinned) for m in misses]
            misses = [Counter(), Counter()]
        for phase, keys in schedule(cases, order):
            totals = result.setdefault(name, {}).setdefault(phase, Counter())

            def retire(old):
                evictions[old] += 1
                size = resident_bytes(old[0])
                if evictions[old] >= eviction_threshold and size <= pinned:
                    retired[int(old[0] >= cut)].access(old)
                    totals["placed"] += size

            for key in sorted(keys):
                gpu = int(key[0] >= cut)
                cache, victim = devices[gpu], retired[gpu]
                size = resident_bytes(key[0])
                if key not in cache.entries:
                    misses[gpu][key] += 1
                    totals["upload"] += size
                    totals["profiled"] += size * (key in sources[gpu])
                    # Unlimited backing RAM. First fit pins on cold load only.
                    if key not in first[gpu] and first_bytes[gpu] + size <= pinned:
                        first[gpu].add(key)
                        first_bytes[gpu] += size
                    totals["first_fit"] += size * (key in first[gpu])
                    promoted = victim.entries.pop(key, 0)
                    victim.bytes -= promoted
                    totals["recent"] += promoted
                cache.access(key, on_evict=retire)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--order", choices=("sequential", "interleaved"), default="interleaved")
    parser.add_argument("--eviction-threshold", type=int, default=1,
                        help="Start placing sources after this many GPU evictions per expert")
    parser.add_argument("--vram-gib", type=int, default=80)
    parser.add_argument("--pinned-gib", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    args = parser.parse_args()
    training, identity = load_cases(args.training)
    holdout, other = load_cases(args.holdout)
    if identity != other or training.keys() & holdout.keys():
        parser.error("Use distinct cases from one checkpoint and CPU profile")
    print(json.dumps(dict(revision=identity[1], profile=identity[-1], training=list(training),
                          holdout=list(holdout), vram_gib=args.vram_gib, order=args.order,
                          eviction_threshold=args.eviction_threshold, pinned_gib_per_gpu={
                              n: coverage(training, holdout, args.vram_gib * GIB, n * GIB,
                                          order=args.order, eviction_threshold=args.eviction_threshold)
                              for n in args.pinned_gib}), indent=2))
