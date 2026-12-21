# SPDX-License-Identifier: Apache-2.0
"""Attribute 8K capture uploads and bound decode traffic with offline future use."""

from collections import Counter
import heapq
from pathlib import Path
import sys

from replay import Pool, load, replay


def minimum(visits, initial, capacity):
    """Minimum fills per pool given the initial keys and simultaneous demand.

    Each visit needs all its keys simultaneously. Relax protection of unused
    keys on the active layer for a lower bound. Evict farthest future use.
    """
    future = {}
    never = len(visits)
    following = [{} for _ in visits]
    for i in reversed(range(len(visits))):
        for key in visits[i]:
            following[i][key] = future.get(key, never)
            future[key] = i
    live = {k: future.get(k, never) for k in initial}
    queue = [(-when, k) for k, when in live.items()]
    heapq.heapify(queue)
    fills = 0
    for i, keys in enumerate(visits):
        held = []
        for key in keys:
            if key not in live:
                if len(live) == capacity:
                    while queue:
                        neg, old = heapq.heappop(queue)
                        if live.get(old) != -neg:
                            continue
                        if old not in keys:
                            del live[old]
                            break
                        held.append((neg, old))
                    else:
                        raise ValueError("no eligible victim")
                fills += 1
            live[key] = following[i][key]
            heapq.heappush(queue, (-live[key], key))
        for item in held:
            heapq.heappush(queue, item)
    return fills


def analyze(data):
    panels = data + data[2:] * 2
    modes = ["scan-last"] * 4 + ["scan"] * 2 + ["scan-last"] * 2
    starts = []
    simulated = replay(panels, modes, starts=starts)
    for label, panel, pools, (_, uploaded) in zip(
        ("A", "B", "AB", "BA", "sum AB", "sum BA", "return AB", "return BA"),
        panels,
        starts,
        simulated,
        strict=True,
    ):
        total = Counter()
        for index, start in enumerate(pools):
            pool = Pool(index)
            visits = [
                {384 * layer + e for e in ids if e % 2 == index % 2}
                for step, layer, ids in panel
                if step >= 0 and (layer >= 40) == (index >= 2)
            ]
            demanded = {k for keys in visits for k in keys}
            total.update(
                demand=len(demanded) * pool.bytes,
                cold=len(demanded - start) * pool.bytes,
                oracle=minimum(visits, start, pool.size) * pool.bytes,
            )
        if not total["cold"] <= total["oracle"] <= uploaded:
            raise ValueError("inconsistent minimum")
        total.update(replayed=uploaded, max_saving=uploaded - total["oracle"])
        print(label, {k: round(v / 2**30, 2) for k, v in total.items()})


if __name__ == "__main__":
    analyze(load(Path(sys.argv[1])))
