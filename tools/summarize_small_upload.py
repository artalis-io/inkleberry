#!/usr/bin/env python3
"""Check sampled decode upload timings against the complete Small miss schedule."""
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

from inkling2_small_blocks import resident_bytes


ARMS = ("pageable", "first", "trained", "pinned")


def traffic(lines, control):
    total = [0]*4
    sample = [0]*4
    predicted = [0.]*4
    for i in range(6*127*48):
        index, n, *masks = map(int, next(lines, "").split())
        if index != i or n != len(masks) or n > 32 or any(m not in range(8) for m in masks):
            raise ValueError("Invalid decode masks")
        size = resident_bytes(i % 48)
        selected = (i // 48) % 127 % 16 == 0
        if selected:
            for a in range(4):
                cost = [0., 0.]
                for m in masks:
                    pinned = a == 3 or (a and m & (1 << a))
                    cost[m & 1] += size / (1 << 30) / (53.55 if pinned else 27.54)
                predicted[a] += max(cost)
        for m in masks:
            for arm in (1, 2, 3):
                if arm == 3 or m & (1 << arm):
                    total[arm] += size
                    if selected:
                        sample[arm] += size
    if next(lines, None) is not None or total[1:] != [control[k] for k in ("first", "trained", "upload")]:
        raise ValueError("Traffic mismatch")
    return sample, predicted


def summarize(rows, sample):
    elapsed = {}
    for rep, c, step, arm, seconds in rows:
        key = tuple(map(int, (rep, c, step, arm)))
        value = float(seconds)
        if key in elapsed or value <= 0 or not math.isfinite(value):
            raise ValueError("Invalid timing")
        elapsed[key] = value
    expected = {(r, c, s, a) for r in range(-1, 6) for c in range(6)
                for s in range(0, 127, 16) for a in range(4)}
    if elapsed.keys() != expected:
        raise ValueError("Incomplete decode timings")
    result = {}
    rng = random.Random(127)
    for arm, name in enumerate(ARMS):
        times = [[elapsed[r, c, s, arm] for c in range(6) for s in range(0, 127, 16)]
                 for r in range(6)]
        totals = list(map(sum, times))
        intervals = sorted(x*1000 for row in times for x in row)
        result[name] = dict(seconds=totals, pinned_bytes=sample[arm], upload_bytes=sample[-1],
                            step_ms=[intervals[math.ceil(q*len(intervals))-1] for q in (.50, .95, .99)],
                            positions_per_second=192/median(totals))
        if arm > 1:
            control = result["first"]["seconds"]
            ratios = []
            for _ in range(10000):
                indices = rng.choices(range(6), k=6)
                ratios.append(median(control[i] for i in indices) / median(totals[i] for i in indices))
            ratios.sort()
            result[name]["vs_first"] = [ratios[250], median(control)/median(totals), ratios[9749]]
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    control, = (r["decode"] for r in map(json.loads, (root/"pins.jsonl").read_text().splitlines())
                if (r["owners"], r["policy"], r["prefill_width"], r["decode_width"]) == ("stripe", "reset", 4, 4))
    with (root/"masks.txt").open() as source:
        sample, predicted = traffic(source, control)
    with (root/"timings.csv").open() as source:
        rows = csv.reader(source)
        if next(rows) != ["repeat", "cohort", "step", "arm", "seconds"]:
            raise ValueError("Unexpected CSV header")
        result = summarize(rows, sample)
        for name, seconds in zip(ARMS, predicted, strict=True):
            result[name]["modeled_seconds"] = seconds
        print(json.dumps(result))
