#!/usr/bin/env python3
"""Compare complete placement sweeps. Never count them as inference."""
import csv
from collections import Counter
import sqlite3
import json
import math
from pathlib import Path
import random
from statistics import median
import sys


def summarize(rows, windows=384, *, staging=False, concurrent=False):
    if staging and concurrent:
        raise ValueError("Mixed placement modes")
    variant = "concurrent" if concurrent else "staged" if staging else "balanced"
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
    for mode, name in enumerate(("layer", "stripe", variant)):
        series = totals[mode]
        intervals = sorted(x*1000 for i in range(6) for x in sweeps[i][mode])
        item = dict(seconds=series, median=median(series), window_ms=[
            intervals[math.ceil(q*len(intervals))-1] for q in (0.50, 0.95, 0.99)])
        if mode:
            ratios, direct = [], []
            for _ in range(10000):
                ids = rng.choices(range(6), k=6)
                ratios.append(median(totals[0][j] for j in ids) / median(series[j] for j in ids))
                if (staging or concurrent) and mode == 2:
                    direct.append(median(totals[1][j] for j in ids) / median(series[j] for j in ids))
            if direct:
                direct.sort()
                item.update(vs_stripe=median(totals[1])/median(series),
                            vs_stripe_interval=[direct[250], direct[9749]])
            ratios.sort()
            item.update(speedup=median(totals[0])/median(series), interval=[ratios[250], ratios[9749]])
        result[name] = item
    return result


def resident_groups(rows, windows=384):
    """Compare equal-work sweeps, each covering eight rows in every window."""
    sweeps = {(batch, mode): [[] for _ in range(7)] for batch in (1, 2, 4, 8) for mode in (0, 1)}
    for repeat, window, batch, policy, elapsed in rows:
        key = int(batch), int(policy)
        index, rep, seconds = int(window), int(repeat), float(elapsed)
        if (key not in sweeps or rep not in range(-1, 6) or index != len(sweeps[key][rep+1])
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid group observation")
        sweeps[key][rep+1].append(seconds)
    if any(len(series) != windows for cell in sweeps.values() for series in cell):
        raise ValueError("Incomplete group sweep")
    totals = {k: list(map(sum, cell[1:])) for k, cell in sweeps.items()}
    result = {}
    for (batch, mode), series in totals.items():
        name = "stripe" if mode else "layer"
        item = dict(seconds=series, median=median(series))
        for label, base in (("vs_layer", (batch, 0)), ("vs_single", (1, mode))):
            rng = random.Random(127)
            ratios = []
            for _ in range(10000):
                ids = rng.choices(range(6), k=6)
                ratios.append(median(totals[base][i] for i in ids) / median(series[i] for i in ids))
            ratios.sort()
            item[label] = [median(totals[base])/median(series), ratios[250], ratios[9749]]
        result[f"{name}_{batch}"] = item
    return result


def profile(db, windows=384):
    """Sweep the policy ranges once. Exclude setup, weight reads and result checks."""
    from analyze_small_campaign import direction, utilization

    variants = db.execute("""
        SELECT DISTINCT text FROM NVTX_EVENTS
        WHERE text IN ('ifn_ep_staged','ifn_ep_concurrent','ifn_ep_balanced')""").fetchall()
    if len(variants) != 1:
        raise ValueError("Mixed placement modes or missing variant")
    policies = ("layer", "stripe", variants[0][0].removeprefix("ifn_ep_"))
    totals = {p: Counter() for p in policies}
    ranges = db.execute("""
        SELECT start,end,text FROM NVTX_EVENTS
        WHERE text IN ('ifn_ep_layer','ifn_ep_stripe','ifn_ep_balanced','ifn_ep_staged','ifn_ep_concurrent') ORDER BY start""")
    events = db.execute("""
        SELECT start,end,deviceId,NULL,NULL,NULL,0 FROM CUPTI_ACTIVITY_KIND_KERNEL
        UNION ALL
        SELECT start,end,deviceId,copyKind,srcKind,dstKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        ORDER BY 1""")
    current = next(events, None)
    previous = 0
    for start, end, name in ranges:
        if start < previous or not end or end <= start:
            raise ValueError("Invalid placement range")
        previous = end
        key = name.removeprefix("ifn_ep_")
        if key not in totals:
            raise ValueError("Mixed placement modes")
        t = totals[key]
        t["windows"] += 1
        t["elapsed_s"] += (end-start)/1e9
        operations, kernels, uploads = [], [], []
        while current and current[0] < end:
            a, b, gpu, kind, src, dst, size = current
            current = next(events, None)
            if b <= start:
                continue
            if a < start or b > end:
                raise ValueError("Activity crosses a synchronized range")
            operations.append((a, b, gpu))
            if kind is None:
                kernels.append((a, b, gpu))
            else:
                label = direction(kind, src, dst)
                t[label + "_bytes"] += size
                if label == "h2d":
                    t[f"gpu{gpu}_upload_bytes"] += size
                    uploads.append((a, b, gpu))
        if not kernels:
            raise ValueError("Expected expert kernels")
        for label, rows in (("device", operations), ("kernel", kernels), ("upload", uploads)):
            usage = utilization(rows, start, end)
            t[label + "_both_s"] += usage["simultaneous_s"]
            t[label + "_union_s"] += sum(usage["active_s"]) - usage["simultaneous_s"]
    if any(t["windows"] != windows for t in totals.values()):
        raise ValueError("Incomplete placement trace")
    return totals


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        if filename.endswith(".sqlite"):
            with sqlite3.connect(Path(filename).resolve().as_uri() + "?mode=ro", uri=True) as db:
                print(json.dumps(profile(db)))
            continue
        with Path(filename).open() as source:
            data = csv.reader(source)
            header = next(data)
            if header == ["repeat", "window", "rows", "policy", "seconds"]:
                print(json.dumps(resident_groups(data)))
                continue
            staging = header == ["repeat", "window", "staging_policy", "seconds"]
            concurrent = header == ["repeat", "window", "concurrent_policy", "seconds"]
            if not staging and not concurrent and header != ["repeat", "window", "policy", "seconds"]:
                raise ValueError("Unexpected placement header")
            print(json.dumps(summarize(data, staging=staging, concurrent=concurrent)))
