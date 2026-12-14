#!/usr/bin/env python3
"""Attribute Nsight time and transfers to marked Small phases, without summing overlap."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from analyze_small_prefill import activity_seconds
from benchmark_small_campaign import summarize


def utilization(rows, start, end):
    """Union of sorted time intervals per device, plus intervals busy on both."""
    last = [start, start]
    busy = [0, 0]
    both = 0
    for a, b, gpu in rows:
        if gpu not in (0, 1) or not start <= a <= b <= end:
            raise ValueError("Unexpected device or activity interval")
        left = max(a, last[gpu])
        busy[gpu] += max(b - left, 0)
        both += max(min(b, last[1 - gpu]) - left, 0)
        last[gpu] = max(last[gpu], b)
    return dict(active_s=[t / 1e9 for t in busy], simultaneous_s=both / 1e9)


def direction(kind, source, dest):
    if kind == 1 or (kind, source, dest) == (10, 1, 2):
        return "h2d"
    if kind == 2:
        return "d2h"
    if (kind, source, dest) == (10, 2, 2):
        return "peer"
    if kind == 8:
        return "d2d"
    raise ValueError((kind, source, dest))


def analyze(db, interval):
    activity = activity_seconds(db, interval)
    devices = utilization(db.execute("""
        SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        ORDER BY 1""", interval * 2), *interval)
    duration = (interval[1] - interval[0]) / 1e9
    if abs(sum(devices["active_s"]) - devices["simultaneous_s"] + activity["neither"] - duration) > 1e-6:
        raise ValueError("Inconsistent device occupancy")
    kernels = {name: [count, ns / 1e6] for name, count, ns in db.execute("""
        SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
        GROUP BY 1 ORDER BY 3 DESC""", interval)}
    api = {name: [count, ns / 1e6] for name, count, ns in db.execute("""
        SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME k
        JOIN StringIds s ON s.id=k.nameId WHERE k.start>=? AND k.end<=?
        GROUP BY 1 ORDER BY 3 DESC""", interval)}
    transfers = Counter()
    copies = []
    for gpu, kind, src, dst, count, size, ns in db.execute("""
        SELECT deviceId,copyKind,srcKind,dstKind,count(*),sum(bytes),sum(end-start)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        GROUP BY 1,2,3,4 ORDER BY 1,2,3,4""", interval):
        label = direction(kind, src, dst)
        transfers[label] += size
        copies.append([gpu, label, src, count, size, ns / 1e6])
    return dict(duration_s=duration, activity_s=activity, devices=devices, transfers=dict(transfers),
                copies=copies, kernels=kernels, runtime=api)


def replay(path, reference):
    output = path.with_suffix("")
    name = "pipeline.json" if (output / "pipeline.json").exists() else "generation.json"
    raw = json.loads((output / name).read_text())
    original = json.loads((reference / name).read_text())
    runs = summarize(output / name)["runs"]
    if raw["prompts"] != original["prompts"] or len(original["runs"]) < len(runs):
        raise ValueError("Wrong baseline inputs or repetition count")
    for a, b in zip(raw["runs"], original["runs"]):
        if (a["tokens"], a["logits_sha256"]) != (b["tokens"], b["logits_sha256"]):
            raise ValueError("Replay drift")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = list(db.execute("""
            SELECT text,start,end FROM NVTX_EVENTS
            WHERE text IN ('ifn_checkpoint_index','ifn_device_setup','ifn_prompt','ifn_decode')
            ORDER BY start"""))
        if [r[0] for r in ranges] != ["ifn_checkpoint_index", "ifn_device_setup"] + ["ifn_prompt", "ifn_decode"] * len(runs):
            raise ValueError("Missing or incomplete NVTX ranges")
        return [dict(phase=name, **analyze(db, (a, b))) for name, a, b in ranges]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.sqlite, args.reference), indent=2))
