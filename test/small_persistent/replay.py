# SPDX-License-Identifier: Apache-2.0
"""Offline replay of the native 8K A, B, AB, BA expert pick trace."""

import argparse
from array import array
from collections import Counter
import heapq
import math
from pathlib import Path
import struct


def load(path, *, prompt=8192, steps=128, widths=(1, 1, 2, 2)):
    panels = []
    with Path(path).open("rb") as f:
        for width in widths:
            events = []
            for step in range(-width, steps):
                for layer in range(48):
                    count = prompt * 8 if step < 0 else width * 8
                    if struct.unpack("=iii", f.read(12)) != (layer, count, step < 0):
                        raise ValueError("unexpected layer or route count")
                    ids = array("i")
                    ids.fromfile(f, count)
                    uses = Counter(ids)
                    if min(uses) < 0 or max(uses) >= 384 or (step >= 0 and width == 1 and len(uses) != 8):
                        raise ValueError("invalid expert")
                    if step < 0:
                        uses.tail = Counter(ids[-32 * 8 :])
                    events.append((step, layer, uses))
            panels.append(events)
        if f.read(1):
            raise ValueError("unexpected trailing data")
    return panels


class Pool:
    def __init__(self, index, wide=False):
        mx = index >= 2
        self.size = (560, 640)[index % 2] if mx else 3400
        if wide:
            self.size = (504, 552)[index % 2] if mx else 3100
        self.bytes = 4608 * 6912 * (33 if mx else 18) // 32
        self.live = {}
        self.heap = []
        self.clock = 0

    def visit(self, layer, experts, score, *, on_evict=None):
        held = []
        traffic = 0
        for e in experts:
            key = 384 * layer + e
            if key not in self.live:
                if len(self.live) == self.size:
                    while True:
                        rank, age, old = heapq.heappop(self.heap)
                        if self.live.get(old) != age or score[old] != rank:
                            continue
                        if old // 384 != layer:
                            if on_evict is not None:
                                on_evict(old, rank)
                            del self.live[old]
                            break
                        held.append((rank, age, old))
                traffic += self.bytes
            self.clock += 1
            self.live[key] = self.clock
            heapq.heappush(self.heap, (score[key], self.clock, key))
        for item in held:
            heapq.heappush(self.heap, item)
        return traffic


def restore(pools, scores, events, budget):
    # Match the native shortlist. Both prompts precede the first decode tick.
    recent = Counter()
    for step, layer, uses in events:
        if step >= 0:
            break
        for e, count in uses.tail.items():
            recent[layer * 384 + e] += count
    moved = 0
    for g in range(2):
        left = budget
        candidates = []
        for key, count in recent.items():
            pool = pools[2 * (key // 384 >= 40) + g]
            if key % 2 == g and key not in pool.live:
                candidates.append((-(scores[key] + 8 * count), key))
        for _, key in sorted(candidates)[:128]:
            layer, e = divmod(key, 384)
            pool = pools[2 * (layer >= 40) + g]
            if pool.bytes <= left:
                left -= pool.visit(layer, [e], scores)
        moved += budget - left
    return moved


def replay(panels, modes, budget=None, *, starts=None, wide=False, observe=None, decay_interval=0):
    pools = [Pool(i, wide) for i in range(4)]
    scores = [0] * (384 * 48)
    results = []
    for events, mode in zip(panels, modes, strict=True):
        interval = 8 if mode == "decay" else decay_interval if mode.endswith("-age") else 0
        mode = mode.removesuffix("-age")
        pre = dec = restored = 0
        ticks = [0] * (events[-1][0] + 1)
        for step, layer, uses in events:
            base = layer * 384
            if step < 0:
                # Only unvisited layers keep the credit. Subtract it before
                # merging the old score into the newly visited layer.
                bonus = 32 if mode in ("scan-last", "scan", "restore", "scan-max", "scan-mean") else 0
                if bonus and layer == 0:
                    scores = [v + bonus for v in scores]
                    for pool in pools:
                        pool.heap = [
                            (scores[k], age, k) for k, age in pool.live.items()
                        ]
                        heapq.heapify(pool.heap)
                for e in range(384):
                    prior = (
                        scores[base + e] - bonus
                        if mode not in ("last", "scan-last") and step == -1 and events[0][0] == -2
                        else 0
                    )
                    seed = min(28, math.isqrt(uses[e]) // 4 * 4)
                    scores[base + e] = (
                        min(28, prior + seed)
                        if mode in ("sum", "scan", "restore")
                        else max(seed, prior)
                    )
                    if mode == "scan-mean" and step == -1 and events[0][0] == -2:
                        scores[base + e] = (prior + seed) // 2
                    pool = pools[2 * (layer >= 40) + e % 2]
                    if e not in uses and base + e in pool.live:
                        heapq.heappush(
                            pool.heap, (scores[base + e], pool.live[base + e], base + e)
                        )
            else:
                if starts is not None and layer == step == 0:
                    starts.append([set(pool.live) for pool in pools])
                if budget and mode == "restore" and layer == step == 0:
                    restored = restore(pools, scores, events, budget)
                if observe and layer == 0 and step in (0, 128, 256, 384):
                    observe(len(results), step, scores, pools)
                if interval and layer == 0 and step and step % interval == 0:
                    scores = [v // 2 for v in scores]
                    for pool in pools:
                        pool.heap = [
                            (scores[k], age, k) for k, age in pool.live.items()
                        ]
                        heapq.heapify(pool.heap)
                for e in uses:
                    scores[base + e] = min(31, scores[base + e] + 4)
            for g in range(2):
                moved = pools[2 * (layer >= 40) + g].visit(
                    layer, (e for e in uses if e % 2 == g), scores
                )
                if step < 0:
                    pre += moved
                else:
                    dec += moved
                    ticks[step] += moved
        results.append(
            (pre, dec, restored, ticks) if budget is not None else (pre, dec)
        )
    return results


def alternating(data):
    # Reuse isolated routes, visiting all 48 layers on one history before
    # switching to its peer. The two ordered prefill scans stay unchanged.
    panels = data[:2]
    for pair, first, second in (
        (data[2], data[0], data[1]),
        (data[3], data[1], data[0]),
    ):
        events = pair[:96]
        for offset in range(48, len(first), 48):
            events.extend(first[offset : offset + 48])
            events.extend(second[offset : offset + 48])
        panels.append(events)
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serial", action="store_true", help="alternate independent scalar steps"
    )
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "results", type=Path, nargs="?", help="verify the corresponding eight-panel run"
    )
    args = parser.parse_args()
    data = load(args.trace)
    if args.serial:
        data = alternating(data)
    baseline = replay(data, ["last"] * 4)
    if args.results:
        # The hardware study continues with combined AB/BA then control AB/BA.
        panels = data + data[2:] * 2
        expected = replay(panels, ["last"] * 4 + ["sum"] * 2 + ["last"] * 2)
        lines = args.results.read_text().splitlines()
        prompts = [
            int(s.split("=")[1]) for s in lines if s.startswith("prompt_uploaded=")
        ]
        decode = [int(s.split("uploaded=")[1]) for s in lines if s.startswith("width=")]
        if list(zip(prompts, decode, strict=True)) != expected:
            raise ValueError("native expert traffic disagrees with trace replay")
        print("Verified eight prefill and decode panels")
    if not args.serial:
        for policy in ("sum", "scan"):
            trial = replay(data + data[2:], ["last"] * 4 + [policy] * 2)
            print("after matched controls", policy, trial[-2:])
        for mib in (0, 512, 2048):
            panels = data + data[2:]
            modes = ["last"] * 2 + ["scan"] * 2 + ["restore"] * 2
            for order, (_, dec, moved, ticks) in zip(
                ("AB", "BA"), replay(panels, modes, mib << 20)[-2:]
            ):
                print(
                    order,
                    "cap MiB/GPU",
                    mib,
                    "restore, decode, first eight, p95 bytes",
                    moved,
                    dec,
                    sum(ticks[:8]),
                    sorted(ticks)[121],
                )
    print("last", baseline)
    for policy in ("max", "sum", "decay"):
        print(policy, replay(data, [policy] * 4))
