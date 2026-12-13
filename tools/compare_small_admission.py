#!/usr/bin/env python3
"""Replay LRU and a frequency-admitted expert cache at equal device budgets."""

import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path

from analyze_small_routes import Cache, GIB, expert_bytes, load_cases, schedule


class Adaptive:
    """Bounded recency window with a decaying frequency admission guard."""

    def __init__(self, budget, window_percent, decay_every):
        self.window_budget = budget * window_percent // 100
        self.protected_budget = budget - self.window_budget
        self.window, self.protected = OrderedDict(), OrderedDict()
        self.window_bytes = self.protected_bytes = 0
        self.frequency = {}
        self.until_decay = self.decay_every = decay_every
        self.hits = self.miss_bytes = self.evictions = self.rejections = 0

    def admit(self, key, size):
        """Return the number of resident payloads displaced, or None on rejection."""
        if size > self.protected_budget:
            self.rejections += 1
            return None
        need = self.protected_bytes + size - self.protected_budget
        victims = []
        displaced_value = 0
        if need > 0:
            for victim, weight in self.protected.items():
                victims.append(victim)
                displaced_value += self.frequency.get(victim, 0) * weight
                need -= weight
                if need <= 0:
                    break
            if self.frequency.get(key, 0) * size <= displaced_value:
                self.rejections += 1
                return None
        for victim in victims:
            self.protected_bytes -= self.protected.pop(victim)
        self.protected[key] = size
        self.protected_bytes += size
        return len(victims)

    def access(self, key):
        self.until_decay -= 1
        if not self.until_decay:
            self.frequency = {key: count // 2 for key, count in self.frequency.items() if count > 1}
            self.until_decay = self.decay_every
        self.frequency[key] = self.frequency.get(key, 0) + 1
        if key in self.protected:
            self.protected.move_to_end(key)
            self.hits += 1
        elif key in self.window:
            self.window.move_to_end(key)
            self.hits += 1
        else:
            size = expert_bytes(key[0])
            self.miss_bytes += size
            if size > self.window_budget:
                self.evictions += self.admit(key, size) or 0
                return
            while self.window_bytes + size > self.window_budget:
                older, weight = self.window.popitem(last=False)
                self.window_bytes -= weight
                displaced = self.admit(older, weight)
                self.evictions += 1 if displaced is None else displaced
            self.window[key] = size
            self.window_bytes += size


def metrics(caches, arrivals, cut):
    continuation_bytes = []
    initial_evictions = sum(cache.evictions for cache in caches)
    hits = Counter()
    count = Counter()
    total_bytes = Counter()
    for phase, experts in arrivals:
        moved = 0
        for key in experts:
            cache = caches[int(key[0] >= cut)]
            before = cache.miss_bytes
            cache.access(key)
            delta = cache.miss_bytes - before
            moved += delta
            hits[phase] += not delta
        count[phase] += len(experts)
        total_bytes[phase] += moved
        if phase == "continuation":
            continuation_bytes.append(moved)
    continuation_bytes.sort()
    n = len(continuation_bytes)
    return dict(
        hits=hits, accesses=count, transferred_bytes=total_bytes,
        evictions=sum(cache.evictions for cache in caches) - initial_evictions,
        continuation_positions=n,
        continuation_mean_bytes=sum(continuation_bytes) / n if n else None,
        continuation_p95_bytes=continuation_bytes[(95 * n - 1) // 100] if n else None,
    )


def rotated_schedule(cases, epoch):
    ordered = list(cases.items())
    rotate = epoch % len(ordered)
    return schedule(dict(ordered[rotate:] + ordered[:rotate]), "interleaved")


def compare(cases, budget, cut, window, decay, epochs, warmup=None, warmup_epochs=0):
    report = {}
    for name in ("lru", "adaptive"):
        caches = [Cache(budget) if name == "lru" else Adaptive(budget, window, decay)
                  for _ in range(2)]
        for epoch in range(warmup_epochs):
            metrics(caches, rotated_schedule(warmup, epoch), cut)
        # Rotate initial arrival priority, preserving token order per request.
        report[name] = [metrics(caches, rotated_schedule(cases, epoch), cut)
                        for epoch in range(epochs)]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--vram-gib", type=int, default=80)
    parser.add_argument("--layer-cut", type=int, choices=range(6, 48, 6), default=24)
    parser.add_argument("--window-percent", type=int, default=10)
    parser.add_argument("--decay-every", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-trace", type=Path, nargs="+")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    args = parser.parse_args()
    if args.vram_gib <= 0 or not 1 <= args.window_percent <= 99 or min(args.decay_every, args.epochs) <= 0:
        parser.error("Expected positive VRAM, decay and epochs, and a window from 1 to 99 percent")
    if args.warmup_epochs < 0 or bool(args.warmup_epochs) != bool(args.warmup_trace):
        parser.error("Provide warmup traces and a positive warmup epoch count together")
    warmup = None
    try:
        cases, identity = load_cases(args.trace)
        if args.warmup_trace:
            warmup, warm_identity = load_cases(args.warmup_trace)
            if warm_identity != identity:
                raise ValueError("Warmup and measured traces must match checkpoint and profile")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(dict(profile=identity[-1], cases=list(cases), vram_gib_per_gpu=args.vram_gib,
                          layer_cut=args.layer_cut, window_percent=args.window_percent,
                          decay_every_per_gpu=args.decay_every, epochs=args.epochs,
                          warmup_cases=list(warmup or ()), warmup_epochs=args.warmup_epochs,
                          results=compare(cases, args.vram_gib * GIB, args.layer_cut,
                                          args.window_percent, args.decay_every, args.epochs,
                                          warmup, args.warmup_epochs)),
                     indent=2))


if __name__ == "__main__":
    main()
