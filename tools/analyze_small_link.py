#!/usr/bin/env python3
"""Export a checked scalar stripe trace or summarize its two-device copy replay."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import expert_events, expert_layouts, stripe_link_bounds, tail_labels


def workload(db, uploads):
    steps = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_scalar_step' ORDER BY start"))
    if len(steps) != 511 or uploads["pageable_bytes"]:
        raise ValueError("Expected one 512-output staged continuation")
    interval = steps[0][0], steps[-1][1]
    posts = list(db.execute("""SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_stage_decode_post'
                               AND start>=? AND end<=? ORDER BY start""", interval))
    copies = [(a, b, d, n) for a, b, d, kind, n in expert_events(db, interval, True) if kind is not None]
    schedule = []
    stripe_link_bounds(steps, posts, copies, uploads["pinned_bytes"], schedule=schedule)
    return schedule, [label for _, _, label in tail_labels(steps[:128]) + tail_labels(steps[128:])]


def summarize(schedule, labels, lines, *, mixed=False, halves=False):
    if mixed and halves:
        raise ValueError("Mixed pin masks describe whole experts")
    sizes = list(map(sum, expert_layouts()))
    for rep in range(4):
        modes = range(2 if mixed else 3)
        for mode in (modes if rep % 2 == 0 else reversed(modes)):
            totals = {}
            elapsed = [0] * len(labels)
            last = 0
            for visit in schedule:
                step, layer, n0, n1 = visit
                # Preserve the original single/dual visit buckets and byte
                # totals, even when both links now serve every miss.
                counts = (n0 + n1,) * 2 if halves else (n0, n1)
                active = []
                seen = set()
                for _ in range(2):
                    row = tuple(map(int, next(lines, "").split()))
                    if len(row) != 9 or row[:6] != (rep, mode, step, layer, *counts):
                        raise ValueError("Replay does not match trace")
                    d, a, b = row[6:]
                    if d not in (0, 1) or d in seen or not last <= a <= b:
                        raise ValueError("Bad replay interval")
                    seen.add(d)
                    if counts[d]:
                        active.append((a, b))
                last = max(b for a, b in active)
                ns = last - min(a for a, b in active)
                if ns <= 0:
                    raise ValueError("Empty transfer")
                elapsed[step] += ns
                kind = "dual" if n0 and n1 else "single"
                totals.setdefault(kind, Counter()).update(ns=ns, payload=(n0 + n1) * sizes[layer >= 40])
            result = dict(rep=rep, mode=mode, ms=sum(elapsed) / len(labels) / 1e6)
            for label in (() if mixed else ("rest", "slowest_5pct")):
                selected = [v for v, group in zip(elapsed[128:], labels[128:]) if group == label]
                result[label] = sum(selected) / len(selected) / 1e6
            for kind, counts in totals.items():
                result[kind] = counts["payload"] / counts["ns"] * 1e9 / 2**30
            yield result
    if next(lines, None) is not None:
        raise ValueError("Excess replay rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("report", type=Path, help="Checked --warm-continuation JSON")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--halves", action="store_true", help="Validate half-bank replay against whole-expert trace")
    args = parser.parse_args()
    if args.halves and not args.replay:
        parser.error("--halves requires --replay")
    with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        visits, labels = workload(db, json.loads(args.report.read_text())["uploads"])
    if args.replay:
        with args.replay.open() as f:
            print(json.dumps(list(summarize(visits, labels, f, halves=args.halves))))
    else:
        for visit in visits:
            print(*visit)
