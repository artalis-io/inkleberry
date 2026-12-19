# SPDX-License-Identifier: Apache-2.0
"""Offline replay of the native 8K A, B, AB, BA expert pick trace."""

from array import array
from collections import Counter
import heapq
import math
from pathlib import Path
import struct
import sys


def load(path):
    panels = []
    with Path(path).open("rb") as f:
        for width in (1, 1, 2, 2):
            events = []
            for step in range(-width, 128):
                for layer in range(48):
                    count = 8192 * 8 if step < 0 else width * 8
                    if struct.unpack("=iii", f.read(12)) != (layer, count, step < 0):
                        raise ValueError("unexpected layer or route count")
                    ids = array("i")
                    ids.fromfile(f, count)
                    uses = Counter(ids)
                    if min(uses) < 0 or max(uses) >= 384:
                        raise ValueError("invalid expert")
                    events.append((step, layer, uses))
            panels.append(events)
        if f.read(1):
            raise ValueError("unexpected trailing data")
    return panels


class Pool:
    def __init__(self, index):
        mx = index >= 2
        self.size = (560, 640)[index % 2] if mx else 3400
        self.bytes = 4608 * 6912 * (33 if mx else 18) // 32
        self.live = {}
        self.heap = []
        self.clock = 0

    def visit(self, layer, experts, score):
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


def replay(panels, modes):
    pools = [Pool(i) for i in range(4)]
    scores = [0] * (384 * 48)
    results = []
    for events, mode in zip(panels, modes, strict=True):
        pre = dec = 0
        for step, layer, uses in events:
            base = layer * 384
            if step < 0:
                for e in range(384):
                    prior = (
                        scores[base + e]
                        if mode != "last" and step == -1 and events[0][0] == -2
                        else 0
                    )
                    seed = min(28, math.isqrt(uses[e]) // 4 * 4)
                    scores[base + e] = (
                        min(28, prior + seed) if mode == "sum" else max(seed, prior)
                    )
                    pool = pools[2 * (layer >= 40) + e % 2]
                    if e not in uses and base + e in pool.live:
                        heapq.heappush(
                            pool.heap, (scores[base + e], pool.live[base + e], base + e)
                        )
            else:
                if mode == "decay" and layer == 0 and step and step % 8 == 0:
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
        results.append((pre, dec))
    return results


if __name__ == "__main__":
    data = load(sys.argv[1])
    baseline = replay(data, ["last"] * 4)
    if len(sys.argv) == 3:
        # The hardware study continues with combined AB/BA then control AB/BA.
        panels = data + data[2:] * 2
        expected = replay(panels, ["last"] * 4 + ["sum"] * 2 + ["last"] * 2)
        lines = Path(sys.argv[2]).read_text().splitlines()
        prompts = [
            int(s.split("=")[1]) for s in lines if s.startswith("prompt_uploaded=")
        ]
        decode = [int(s.split("uploaded=")[1]) for s in lines if s.startswith("width=")]
        if list(zip(prompts, decode, strict=True)) != expected:
            raise ValueError("native expert traffic disagrees with trace replay")
        print("Verified eight prefill and decode panels")
    print("last", baseline)
    for policy in ("max", "sum", "decay"):
        print(policy, replay(data, [policy] * 4))
