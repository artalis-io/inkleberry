#!/usr/bin/env python3
"""Replay real generated routes with the Small qualification driver's admission policy."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys

from inkling2_small_blocks import resident_bytes
from replay_small_decode import LAYERS, STEPS, read_prompt
from replay_small_placement import placement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_text import WindowFrequency


POLICIES = ("lru", "prompt", "frequency", "mru", "reset", "age")


class Slots:
    """One GPU's device-payload budget. No allocator or PCIe timing assumptions."""

    def __init__(self, budget, policy, *, on_upload=None):
        self.on_upload = on_upload
        if budget <= 0 or policy not in POLICIES:
            raise ValueError("Invalid cache configuration")
        self.policy = policy
        self.budget = budget
        self.order = OrderedDict()
        self.used = 0
        self.score = None if policy == "lru" else WindowFrequency()

    def boundary(self):
        if self.policy == "reset":
            self.score.reset(self.order)
        elif self.policy == "age":
            previous = self.score
            self.score = WindowFrequency()
            self.score.scores = {k: v//4 for k, v in previous.scores.items() if v >= 4}
            for key in self.order:
                self.score.queues[self.score.scores.get(key, 0)][key] = None

    def group(self, layer, ids, prompt):
        size = resident_bytes(layer)
        held = {(layer, e) for e in ids}
        if size * len(held) > self.budget:
            raise ValueError("Active group exceeds budget")
        moved = 0
        for expert in ids:
            key = layer, expert
            if key in self.order:
                self.order.move_to_end(key)
            else:
                while self.used + size > self.budget:
                    if self.score and (prompt or self.policy != "prompt"):
                        victim = self.score.victim(held, self.policy in ("mru", "reset", "age"))
                    else:
                        victim = next(iter(self.order))
                    self.used -= self.order.pop(victim)
                    if self.score:
                        self.score.forget(victim)
                self.order[key] = size
                self.used += size
                moved += size
                if self.on_upload is not None:
                    self.on_upload(key, prompt)
            if self.score:
                self.score.touch(key, self.order, prompt)
        if any(k not in self.order for k in held):
            raise ValueError("Active selection was evicted")
        return moved


def read_steps(path):
    steps = [[] for _ in range(STEPS)]
    with path.open() as source:
        for layer in range(LAYERS):
            for step in steps:
                row = list(map(int, next(source, "").split()))
                if len(row) != 65 or row[0] != layer:
                    raise ValueError("Missing or out-of-order layer")
                lanes = [row[i:i+8] for i in range(1, 65, 8)]
                if any(x != sorted(set(x)) or x[0] < 0 or x[-1] >= 384 for x in lanes):
                    raise ValueError("Invalid expert IDs")
                step.append(lanes)
        if next(source, None) is not None:
            raise ValueError("Trailing decode data")
    return steps


def run(slots, owners, prompts, steps, active):
    def demand(layer, picks, prompt):
        # Match --frequency-rows 64 before partitioning by device.
        if prompt and slots[0].score:
            picks = [e for i in range(0, len(picks), 512)
                     for e in dict.fromkeys(picks[i:i+512])]
        by_gpu = [[], []]
        for e in picks:
            by_gpu[owners[layer][e]].append(e)
        return [s.group(layer, ids, prompt) for s, ids in zip(slots, by_gpu) if ids]

    for cache in slots:
        cache.boundary()
    prefill = sum(sum(demand(layer, ids, True))
                  for i in active for layer, ids in prompts[i])
    uploads, critical = [], []
    for layers in steps:
        moved = span = 0
        for layer, lanes in enumerate(layers):
            sizes = demand(layer, (e for i in active for e in lanes[i]), False)
            moved += sum(sizes)
            span += max(sizes)
        uploads.append(moved)
        critical.append(span)
    return dict(prefill=prefill, uploads=uploads, critical=critical)


def panels(width):
    # Independent cold and immediate repeat at each width on identical lanes.
    for i in range(0, 8, width):
        cohort = list(range(i, i+width))
        yield [("cold", cohort), ("repeat", cohort)]
    # Only train on dev. Each cold start precedes one unseen holdout cohort.
    if width <= 4:
        for i in range(0, 8, 2*width):
            dev = list(range(i, i+2*width, 2))
            yield [("dev", dev), ("unseen", [j+1 for j in dev])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Campaign directory containing decode2 and decrows1")
    parser.add_argument("--vram-mib", nargs=2, type=int, default=[75776, 81920])
    parser.add_argument("--policy", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--width", choices=(1, 2, 4, 8), type=int, nargs="+", default=(8, 4, 2, 1))
    parser.add_argument("--held-only", action="store_true",
                        help="Replay just the four held prompts used by the live admission benchmark")
    parser.add_argument("--map", choices=("stripe", "layer"), default="stripe")
    args = parser.parse_args()
    base = args.root/"decrows1/replay"
    steps = read_steps(base/"routes.txt")
    prompts = [read_prompt(args.root/"decode2"/f"cap-{suite}"/"rotation"/f"prompt-{i}.jsonl")
               for i in range(4) for suite in ("dev", "held")]
    owners = placement([])[args.map]
    prior = json.loads((base/"traffic.json").read_text())
    budgets = [n << 20 for n in args.vram_mib]
    for width in ([4] if args.held_only else args.width):
        for policy in args.policy:
            sequences = panels(width)
            if args.held_only:
                sequences = [[(phase, [1, 3, 5, 7]) for phase in ("first", "again")]]
            for sequence in sequences:
                caches = [Slots(n, policy) for n in budgets]
                for phase, active in sequence:
                    r = run(caches, owners, prompts, steps, active)
                    if policy == "lru" and phase in ("cold", "repeat") and budgets == prior["budgets"]:
                        old = prior[args.map][str(width)][active[0]//width]
                        cold = phase == "cold"
                        if (r["uploads"] != old["cold_uploads" if cold else "uploads"]
                                or r["prefill"] != old["prefill_upload" if cold else "repeat_prefill"]
                                or not cold and sum(r["critical"]) != old["max_link_sum"]):
                            raise ValueError("LRU control does not match pinned replay")
                    print(json.dumps(dict(width=width, policy=policy, phase=phase, lanes=active,
                                          budgets=budgets, placement=args.map, **r)), flush=True)


if __name__ == "__main__":
    main()
