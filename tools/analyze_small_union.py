#!/usr/bin/env python3
"""Prepare and summarize the Small two-lane expert shape replay."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from replay_small_continuation import prompt_union


def shapes(directory):
    panel = json.loads((directory / "interleaved.json").read_text())
    if (panel["tc_interleave"] != "stripe" or not panel["prompt_turnover"]
            or len(panel["runs"]) != 3 or len(panel["prompts"]) != 6):
        raise ValueError("Expected a warm-up and two independent prompt pairs")
    rows = [[], []]
    for i in (1, 2):
        trace = json.loads((directory / f"continuation-{i}.json").read_text())
        lengths = list(map(len, panel["prompts"][2*i:2*i+2]))
        if lengths != [8192, 8192] or not trace["striped"]:
            raise ValueError("Expected two striped 8K lanes")
        prompt_union(trace, panel["runs"][i]["lanes"], lengths)
        for layer in range(48):
            for gpu in range(2):
                counts = [lane["demand"][layer].get(str(e), 0)
                          for lane in trace["prompt_lanes"] for e in range(gpu, 384, 2)]
                rows[gpu].append([layer, *counts])
    return rows


def timings(rows, lines):
    times = {}
    for index, line in enumerate(lines):
        layer, run, arm, picks, ms = line.split()
        group = index // 10
        key = group, int(run), int(arm)
        if (group >= len(rows) or int(layer) != rows[group][0] or int(picks) != sum(rows[group][1:])
                or key[1] not in range(5) or key[2] not in (0, 1) or key in times
                or not isfinite(float(ms)) or float(ms) <= 0):
            raise ValueError("Inconsistent replay timing")
        times[key] = float(ms)
    if len(times) != len(rows) * 10:
        raise ValueError("Incomplete replay")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    devices = []
    for gpu, rows in enumerate(shapes(args.trace)):
        path = args.output / f"gpu{gpu}.in"
        data = "".join(" ".join(map(str, row)) + "\n" for row in rows)
        if args.prepare:
            with path.open("x") as stream:
                stream.write(data)
            continue
        if data != path.read_text():
            raise ValueError("Replay input differs from captured demands")
        devices.append(timings(rows, path.with_suffix(".out").read_text().splitlines()))
        separate = sum(n > 0 for row in rows for n in row[1:])
        joint = sum(a + b > 0 for row in rows for a, b in zip(row[1:193], row[193:], strict=True))
        print(f"GPU {gpu} expert groups {separate} -> {joint}")
    if args.prepare:
        return
    for name, ids in (("all", range(96)), ("NVFP4", [i for i in range(96) if i % 48 < 40]),
                      ("MXFP8", [i for i in range(96) if i % 48 >= 40])):
        for arm in (0, 1):
            values = [sum(max(d[i, run, arm] for d in devices) for i in ids) for run in range(5)]
            print(name, ("separate", "combined")[arm], "min/median/max ms",
                  *(round(x, 2) for x in (min(values), median(values), max(values))))


if __name__ == "__main__":
    main()
