#!/usr/bin/env python3
"""Compare complete resident placement sweeps. Never count them as inference."""
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
import sys


def summarize(rows, windows=384):
    sweeps = {i: [[], [], []] for i in range(-1, 6)}
    for repeat, window, policy, elapsed in rows:
        rep, index, mode = int(repeat), int(window), int(policy)
        seconds = float(elapsed)
        if (rep not in sweeps or mode not in range(3) or index != len(sweeps[rep][mode])
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid placement observation")
        sweeps[rep][mode].append(seconds)
    if any(len(series) != windows for row in sweeps.values() for series in row):
        raise ValueError("Incomplete placement sweep")
    rng = random.Random(127)
    totals = [[sum(sweeps[i][mode]) for i in range(6)] for mode in range(3)]
    result = {}
    for mode, name in enumerate(("layer", "stripe", "balanced")):
        series = totals[mode]
        intervals = sorted(x*1000 for i in range(6) for x in sweeps[i][mode])
        item = dict(seconds=series, median=median(series), window_ms=[
            intervals[math.ceil(q*len(intervals))-1] for q in (0.50, 0.95, 0.99)])
        if mode:
            ratios = []
            for _ in range(10000):
                ids = rng.choices(range(6), k=6)
                ratios.append(median(totals[0][j] for j in ids) / median(series[j] for j in ids))
            ratios.sort()
            item.update(speedup=median(totals[0])/median(series), interval=[ratios[250], ratios[9749]])
        result[name] = item
    return result


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        with Path(filename).open() as source:
            data = csv.reader(source)
            if next(data) != ["repeat", "window", "policy", "seconds"]:
                raise ValueError("Unexpected placement header")
            print(json.dumps(summarize(data)))
