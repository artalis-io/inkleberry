#!/usr/bin/env python3
"""Replay Small layer-major temporal blocks against two byte-limited GPU LRUs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_routes import Cache, GIB, expert_bytes, load_cases


def resident_bytes(layer):
    # The two NVFP4 denominators stay on the host.
    return expert_bytes(layer) - (8 if layer < 40 else 0)


def replay_blocks(cases, width, budgets, cut=24, passes=2):
    if (width < 1 or len(budgets) != 2 or min(budgets) < 0 or passes < 1
            or not 0 < cut < 48 or cut % 6):
        raise ValueError("Invalid block replay geometry")
    caches = [Cache(n, resident_bytes) for n in budgets]
    for _ in range(passes):
        totals = {phase: Counter() for phase in ("prompt", "continuation")}
        for rows in cases.values():
            for phase, counts in totals.items():
                tokens = [keys for p, keys in rows if p == phase]
                for start in range(0, len(tokens), width):
                    block = tokens[start:start + width]
                    counts["positions"] += len(block)
                    counts["blocks"] += 1
                    for layer in range(48):
                        cache = caches[int(layer >= cut)]
                        size = resident_bytes(layer)
                        seen = set()
                        for row in block:
                            keys = sorted(row[layer * 8:layer * 8 + 8])
                            counts["groups"] += 1
                            counts["resident"] += all(k in cache.entries for k in keys)
                            counts["selected_bytes"] += len(keys) * size
                            for key in keys:
                                if key not in cache.entries:
                                    counts["upload_bytes"] += size
                                cache.access(key)
                                seen.add(key)
                        counts["distinct_bytes"] += len(seen) * size
        yield totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    parser.add_argument("--width", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--vram-gib", nargs=2, type=int, default=[80, 80])
    parser.add_argument("--cut", type=int, default=24)
    args = parser.parse_args()
    cases, identity = load_cases(args.trace)
    budgets = [n * GIB for n in args.vram_gib]
    print(json.dumps(dict(revision=identity[1], profile=identity[-1], cases=list(cases),
                          budgets=budgets, cut=args.cut, widths={
                              w: list(replay_blocks(cases, w, budgets, args.cut)) for w in args.width
                          }), indent=2))
