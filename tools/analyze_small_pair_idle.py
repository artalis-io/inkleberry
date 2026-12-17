#!/usr/bin/env python3
"""Measure device gaps inside exclusive stage-pair expert callbacks."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import checked_stage_events, expert_events


def split_host(spans, calls):
    """Intersect one worker's descriptor gaps with its CUDA runtime calls."""
    totals = Counter()
    spans = iter(spans)
    span = next(spans, None)
    previous = 0
    for start, end, name in calls:
        if not previous <= start <= end:
            raise ValueError("Overlapping runtime calls")
        previous = end
        while span and span[1] <= start:
            span = next(spans, None)
        if not span:
            break
        # The next descriptor copy separates consecutive spans.
        if start < span[1] and span[0] < end:
            totals[name] += min(end, span[1]) - max(start, span[0])
    return totals


def gaps(windows, operations, spans=None):
    """Split each idle gap at entry to the next operation's launch API."""
    totals = defaultdict(Counter)
    labels = defaultdict(Counter)
    ops = iter(operations)
    op = next(ops, None)
    last = 0
    for start, end, owner in windows:
        if not last <= start < end:
            raise ValueError("Invalid joint ownership")
        last = end
        while op and op[1] <= start:
            op = next(ops, None)
        cursor = previous = start
        before = "entry"
        local = Counter()
        refill = False
        while op and op[0] < end:
            a, b, submitted, thread, label, size = op
            if not previous <= a < b <= end or submitted is None or submitted > a:
                raise ValueError("Unmatched CUDA launch or crossing activity")
            # A 90 KiB transfer from the other worker may already be queued.
            if (thread != owner or submitted < start) and label != "handoff":
                raise ValueError("Unmatched CUDA launch or crossing activity")
            previous = a
            if label == "bank":
                local["bytes"] += size
                refill = True
            if a > cursor:
                delay = max(0, submitted - cursor)
                if spans is not None and delay and before == label == "copy1:48":
                    spans[owner].append((cursor, submitted))
                local["host"] += delay
                local["submitted"] += a - cursor - delay
                labels[before + " -> " + label].update(host=delay, gap=a-cursor, count=1)
            if b > cursor:
                local["active"] += b - max(a, cursor)
                before = label
                cursor = b
            op = next(ops, None)
        if cursor == start:
            raise ValueError("Empty joint callback")
        local.update(exit=end-cursor, wall=end-start, calls=1)
        totals["refill" if refill else "resident"].update(local)
    return dict(totals=totals, edges=labels)


def analyze(path, reference):
    trial = json.loads((path.with_suffix("") / "interleaved.json").read_text())
    control = json.loads(reference.read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    if (trial != control or trial["tc_interleave"] != "stage-pairs" or len(runs) < 2
            or len(runs) != len(original) or trial["generate"] < 2):
        raise ValueError("Mismatched panels")
    steps = trial["generate"] - 1
    for run, baseline in zip(runs, original):
        if (len(run["lanes"]) != 4 or any(run["swap_bytes"]) or run["paired_steps"] != 2 * steps
                or run["cache_trial"] != baseline["cache_trial"]):
            raise ValueError("Wrong B=4 configuration")
        for lane, ref in zip(run["lanes"], baseline["lanes"], strict=True):
            if len(lane["tokens"]) != steps+1 or any(lane[k] != ref[k] for k in (
                    "tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks")):
                raise ValueError("Divergent lane")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = list(db.execute("""SELECT start,end,globalTid,text FROM NVTX_EVENTS
            WHERE text IN ('ifn_pair_step','ifn_stage_joint') ORDER BY start"""))
        threads = {t for _, _, t, _ in events}
        if len(threads) != 2:
            raise ValueError("Expected two workers")
        windows = [[], []]
        for tid in threads:
            lane = [(a,b,label) for a,b,t,label in events if t == tid]
            if [r[2] for r in lane] != (["ifn_pair_step"] + ["ifn_stage_joint"] * 48) * steps:
                raise ValueError("Incomplete callbacks")
            for i, (a, b, _) in enumerate(lane):
                if i % 49:
                    if not lo <= a < b <= hi:
                        raise ValueError("Wrong step")
                    windows[(i % 49 - 1) // 24].append((a,b,tid))
                else:
                    lo, hi = a, b
        bounds = events[0][0], max(r[1] for r in events)
        chunk = trial["decode_stage"]["chunk_mib"] << 20
        tiers = runs[1]["decode_expert_tiers"]
        for _ in checked_stage_events(expert_events(db, bounds, True), tiers, chunk):
            pass
        result = []
        for gpu in (0, 1):
            ops = db.execute("""WITH ops AS (
                SELECT k.start,k.end,k.correlationId,s.value AS label,0 AS size
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE k.deviceId=? AND k.start>=? AND k.end<=?
                UNION ALL
                SELECT start,end,correlationId,CASE WHEN bytes=92160 AND copyKind IN (1,2) THEN 'handoff'
                  WHEN srcKind=1 AND dstKind=2 AND bytes >= 65536 AND copyKind IN (1,10)
                  THEN 'bank' ELSE printf('copy%d:%d',copyKind,bytes) END,bytes
                FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND start>=? AND end<=?)
                SELECT o.start,o.end,r.start,r.globalTid,o.label,o.size FROM ops o
                LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=o.correlationId
                ORDER BY o.start""", (gpu,*bounds,gpu,*bounds))
            spans = defaultdict(list)
            data = gaps(sorted(windows[gpu]), ops, spans)
            runtime = Counter()
            for tid, intervals in spans.items():
                calls = db.execute("""SELECT r.start,r.end,s.value
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                    WHERE r.globalTid=? AND r.end>? AND r.start<? ORDER BY r.start""",
                                   (tid, intervals[0][0], intervals[-1][1]))
                runtime.update(split_host(intervals, calls))
            data["descriptor_runtime"] = runtime
            if data["totals"]["refill"]["bytes"] != tiers[gpu]["staged_upload_bytes"]:
                raise ValueError("Refill bytes mismatch")
            result.append(data)
        return dict(transitions=4*steps, devices=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.sqlite, args.reference)))
