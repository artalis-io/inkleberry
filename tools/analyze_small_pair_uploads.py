#!/usr/bin/env python3
"""Attribute striped pair versus serial decode traffic on identical recorded routes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from inkling2_small_blocks import resident_bytes
from replay_small_continuation import replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_tc_pair import qualify


def account(trace, steps, actual, *, striped):
    """Count first fills at the executing GPU and bytes beyond those fills."""
    if trace.get("striped", False) != striped or trace.get("width", 1) != (2 if striped else 1):
        raise ValueError("Unexpected route layout")
    stats = replay(trace, steps, actual, mode="protected" if striped else "local")
    initial = [set(map(tuple, keys)) for keys in trace["initial"]]
    seen = set()
    rows = [Counter(first=0, remote=0, extra=0, total=0) for _ in range(48)]
    for layer, ids, uploaded, *_ in trace["routes"]:
        size = resident_bytes(layer)
        first = 0
        for e in ids:
            key = (layer, e)
            if key in seen:
                continue
            seen.add(key)
            gpu = e % 2 if striped else int(layer >= 24)
            if key not in initial[gpu]:
                first += size
                if key in initial[1-gpu]:
                    rows[layer]["remote"] += size
        if not first <= uploaded <= len(set(ids)) * size:
            raise ValueError("Upload inconsistent with initial ownership and routes")
        rows[layer].update(first=first, extra=uploaded-first, total=uploaded)
    if sum(r["first"] for r in rows) != stats["compulsory"]:
        raise ValueError("First fills differ from replay")
    return rows


def compare(pair, left, right, steps, actual):
    traces = [pair, left, right]
    joint, a, b = [account(t, steps, counts, striped=i == 0)
                   for i, (t, counts) in enumerate(zip(traces, actual, strict=True))]
    for x, y, z in zip(*(t["routes"] for t in traces), strict=True):
        if x[1] != y[1] + z[1]:
            raise ValueError("Decode history differs between pair and isolated lanes")
    for row, other in zip(a, b, strict=True):
        row.update(other)
    return [dict(layer=i, serial=a[i], pair=joint[i]) for i in range(48)]


def analyze(serial, trial):
    control = json.loads((serial / "generation.json").read_text())
    panel = json.loads((trial / "interleaved.json").read_text())
    qualify(control, panel)
    if panel["tc_interleave"] != "stripe" or panel["layer_cut"] != 24:
        raise ValueError("Expected 24/24 control and paired stripes")
    for i, run in enumerate(panel["runs"]):
        steps = run["paired_steps"]
        if any(len(lane["tokens"]) != steps+1 for lane in run["lanes"]):
            raise ValueError("Partial pair")
        traces, totals = [], []
        for directory, index, record in ((trial, i, run), (serial, 2*i, control["runs"][2*i]),
                                         (serial, 2*i+1, control["runs"][2*i+1])):
            if not record.get("continuation_trace"):
                raise ValueError("Missing continuation recording")
            traces.append(json.loads((directory / f"continuation-{index}.json").read_text()))
            totals.append([t["expert_upload_bytes"] for t in record["decode_expert_tiers"]])
        yield dict(run=i, steps=steps, layers=compare(*traces, steps, totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    for result in analyze(args.serial, args.trial):
        print(json.dumps(result))
