#!/usr/bin/env python3
"""Optimistic expert transfer floors. Future routes are never used by inference."""
import argparse
from heapq import heappop, heappush
import json
from pathlib import Path

from inkling2_small_blocks import resident_bytes
from replay_small_placement import placement
from replay_small_turnover import load


def floor(groups, budget, weight):
    """Minimum empty-cache demand if each byte is its own cache page.

    Evict bytes with the farthest next use. Bytes within one expert have
    identical access times, so one heap item can represent many pages.
    Reserve each complete group before allowing any member to be evicted.
    """
    upcoming = {}
    future = []
    end = len(groups)
    for i in reversed(range(end)):
        future.append([(k, upcoming.get(k, end)) for k in groups[i]])
        upcoming.update(dict.fromkeys(groups[i], i))
    distinct = sum(map(weight, upcoming))
    live, heap = {}, []
    used = uploaded = 0
    for i, group in enumerate(reversed(future)):
        # Entries for the active group are stale until all new loads finish.
        for key, _ in group:
            size = weight(key)
            missing = size - live.pop(key, (0, i))[0]
            used += missing
            uploaded += missing
        while used > budget:
            if not heap:
                raise ValueError("Expert group larger than device")
            neg, key = heappop(heap)
            if key not in live or live[key][1] != -neg:
                continue
            size, when = live.pop(key)
            evict = min(size, used-budget)
            used -= evict
            if evict < size:
                live[key] = (size-evict, when)
                heappush(heap, (neg, key))
        for key, when in group:
            live[key] = (weight(key), when)
            heappush(heap, (-when, key))
    # Even perfect preloading can save at most one initial cache fill.
    return dict(distinct=distinct, empty=uploaded, optimistic=max(0, uploaded-budget))


def bounds(lanes, owners, budgets):
    streams = [[], []]
    for step in zip(*(decode for _, decode in lanes), strict=True):
        for layer, rows in enumerate(zip(*step, strict=True)):
            keys = {(layer, expert) for row in rows for expert in row}
            for gpu in range(2):
                streams[gpu].append({k for k in keys if owners[layer][k[1]] == gpu})
    return [floor(groups, n, lambda key: resident_bytes(key[0]))
            for groups, n in zip(streams, budgets, strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--vram-mib", nargs=2, type=int, default=[75776, 81920])
    args = parser.parse_args()
    lanes = load(args.capture, args.reference)
    plans = placement([])
    for name in ("layer", "stripe"):
        for i in range(0, len(lanes), 4):
            budgets = [n << 20 for n in args.vram_mib]
            print(json.dumps(dict(owners=name, cohort=i//4, budgets=budgets,
                                  devices=bounds(lanes[i:i+4], plans[name], budgets))))
