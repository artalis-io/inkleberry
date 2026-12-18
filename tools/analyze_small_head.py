#!/usr/bin/env python3
"""Attribute head queue delays in previously qualified Small four-pair panels."""
import argparse
from collections import Counter
import json
from math import ceil, isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_tc_pair import warm_rates


def windows(run):
    """Sweep GPU 0 ownership against head wait and post-readback host windows."""
    spans = run["stage_spans"]
    lanes = run["lanes"]
    events = []
    waits = []

    def interval(kind, a, b):
        if b > a:
            events.extend(((a, 1, kind), (b, -1, kind)))

    if len(spans) != 4 or len(lanes) != 8:
        raise ValueError("Expected four independent pairs")
    start = run["wall_seconds"] - run["decode_seconds"]
    if not 0 <= start < run["wall_seconds"] < float("inf"):
        raise ValueError("Invalid decode interval")
    for i, history in enumerate(spans):
        left, right = (row["emissions"] for row in lanes[2*i:2*i+2])
        if (len(left) < 2 or left[1:] != right[1:] or len(history) != 3*(len(left)-1)
                or not all(0 <= first <= start for first in (left[0], right[0]))):
            raise ValueError("Misaligned emission histories")
        for j in range(len(left)-1):
            (body, a, b), (peer, c, d), (head, e, f) = history[3*j:3*j+3]
            out = left[j+1]
            if ((body, peer, head) != (0, 1, 0) or not isfinite(out)
                    or not max(start, left[j]) <= a < b <= c < d <= e < f <= out <= run["wall_seconds"]):
                raise ValueError("Invalid stage chronology")
            interval("body", a, b)
            interval("head", e, f)
            interval("queue", d, e)
            interval("publish", f, out)
            waits.append(e-d)

    active = Counter()
    costs = Counter()
    previous = start
    delayed = 0
    body_start = start
    for now, delta, kind in sorted(events):
        dt = now-previous
        owner = "body" if active["body"] else "head" if active["head"] else "idle"
        costs[owner] += dt
        # The queue is a sum of per-pair delays. Publication overlap is a union.
        costs["wait_"+owner] += active["queue"]*dt
        if active["publish"]:
            costs["publish_"+owner] += dt
        if kind == "body":
            if delta == 1:
                delayed = active["queue"]
                body_start = now
            else:
                # A head ready before body admission could have been prioritized.
                # A head arriving mid-body would require preemption instead.
                costs["wait_later_body"] += delayed*(now-body_start)
        active[kind] += delta
        if active["body"]+active["head"] > 1:
            raise ValueError("Concurrent GPU 0 owners")
        previous = now
    costs["idle"] += run["wall_seconds"]-previous
    return costs, waits


def summarize(panel):
    if (panel["tc_interleave"] != "stage-pairs" or panel["generate"] != 128
            or len(panel["runs"]) != 3 or panel["layer_cut"] != 24):
        raise ValueError("Expected three bursts of 128 outputs")
    totals = Counter()
    waits = []
    labels = set()
    for i, run in enumerate(panel["runs"]):
        policy = run["stage_admission"], run.get("head_release", "emission"), run.get("head_priority", "fifo")
        if (policy[0] not in ("fifo", "two-turn") or policy[1] not in ("emission", "native-return")
                or policy[2] not in ("fifo", "queued-first")
                or run["release_policy"] != "early" or any(run["swap_bytes"])):
            raise ValueError("Unexpected release policy or swap")
        labels.add(policy)
        costs, delays = windows(run)
        if len(delays) != 508 or any(len(l["emissions"]) != 128 for l in run["lanes"]):
            raise ValueError("Incomplete burst")
        if i:
            totals.update(costs)
            waits.extend(delays)
    if len(labels) != 1:
        raise ValueError("Policies changed during measurement")
    rates = warm_rates(panel)
    if rates["process_storage_read_bytes"] != {"prefill": 0, "decode": 0}:
        raise ValueError("Storage interference or missing traffic counters")
    return dict(policy=labels.pop(), wait_p99_ms=1000*sorted(waits)[ceil(.99*len(waits))-1],
                ownership_s=dict(totals), **rates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.panels:
        print(json.dumps(dict(path=str(path), **summarize(json.loads(path.read_text()))), allow_nan=False))
