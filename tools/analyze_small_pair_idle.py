#!/usr/bin/env python3
"""Measure device gaps inside exclusive pair and quartet expert callbacks."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import checked_stage_events, expert_events, expert_uploads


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


def gaps(windows, operations, spans=None, *, handoff_workers=()):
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
            # A different pair's synchronous handoff can straddle a
            # callback boundary on the destination. Charge only the
            # intersection. Never clip a kernel or an expert upload.
            if (a < start and label == "handoff" and size == 92160 and thread in handoff_workers
                    and thread != owner and submitted is not None and submitted <= a):
                local["handoff_clips"] += 1
                a = start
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


def joint_windows(events, steps, width, *, rows=None):
    if rows is None:
        rows = width // 2
    if (width, rows) not in ((4, 2), (8, 2), (8, 4)):
        raise ValueError("Invalid pair or quartet geometry")
    threads = {t for _, _, t, _ in events}
    if len(threads) != width // 2:
        raise ValueError("Unexpected worker count")
    windows = [[], []]
    leaders = 0
    for tid in threads:
        lane = [(a,b,label) for a,b,t,label in events if t == tid]
        # Only the second pair executes the quartet expert callback.
        previous = 0
        for a, b, label in lane:
            if label == "ifn_pair_step":
                if not previous <= a < b:
                    raise ValueError("Invalid pair lifetime")
                previous = b
        if rows == 4 and [r[2] for r in lane] == ["ifn_pair_step"] * steps:
            leaders += 1
            continue
        if [r[2] for r in lane] != (["ifn_pair_step"] + ["ifn_stage_joint"] * 48) * steps:
            raise ValueError("Incomplete callbacks")
        for i, (a, b, _) in enumerate(lane):
            if i % 49:
                if not lo <= a < b <= hi:
                    raise ValueError("Wrong step")
                windows[(i % 49 - 1) // 24].append((a,b,tid))
            else:
                lo, hi = a, b
    if leaders != (2 if rows == 4 else 0):
        raise ValueError("Unexpected quartet leaders")
    return [sorted(device) for device in windows]


def queued_work(run, rows):
    """Time holding a body stage while another group's inputs are available."""
    from inkling2_small_tc_pair import stage_ownership

    ownership = stage_ownership(run, len(run["lanes"]), rows=rows)
    if "handoff_complete" not in run:
        raise ValueError("Expected handoff stamps")
    events = [[], []]

    def add(gpu, kind, a, b):
        if b > a:
            events[gpu].extend(((a, kind, 1), (b, kind, -1)))

    start = run["wall_seconds"] - run["decode_seconds"]
    for group, spans in enumerate(run["stage_spans"]):
        emissions = run["lanes"][group*rows]["emissions"]
        for i, done in enumerate(run["handoff_complete"][group]):
            (_, enter, _), (_, cross, leave), (_, resume, _) = spans[3*i:3*i+3]
            add(0, "body", enter, done)
            add(1, "body", cross, leave)
            add(0, "next", max(start, emissions[i]), enter)
            add(1, "next", done, cross)
            add(0, "head", leave, resume)

    result = []
    for gpu, expected in enumerate(("first_s", "second_s")):
        previous = start
        active, times = Counter(), Counter()
        for stamp, kind, delta in sorted(events[gpu]):
            if active["body"]:
                bucket = "next" if active["next"] else "head_only" if active["head"] else "none"
                times[bucket] += stamp - previous
            active[kind] += delta
            previous = stamp
        if abs(sum(times.values()) - ownership[expected]) > 1e-6:
            raise ValueError("Stage service mismatch")
        result.append(times)
    return result


def other_work(events, windows, gpu, activities):
    """Intersect locally exposed DMA with optimistic other-group eligibility.

    Count an entire stage as eligible after the preceding stage's final
    expert call, ignoring residual work, handoff, launch and lock costs.
    Prioritize a waiting body over head work and count all waiters once.
    """
    owners = {tid for _, _, tid in windows[gpu]}
    if len(owners) not in (2, 4):
        raise ValueError("Expected two or four independent groups")
    eligible = {}
    for tid in owners:
        steps = [(a, b) for a, b, t, label in events if t == tid and label == "ifn_pair_step"]
        parts = [[(a, b) for a, b, t in device if t == tid] for device in windows]
        if not steps or any(len(part) != len(steps)*24 for part in parts):
            raise ValueError("Incomplete stage history")
        intervals = []
        previous = events[0][0]
        for i, (start, end) in enumerate(steps):
            first, last = i*24, i*24 + 23
            a, b = parts[0][first][0], parts[0][last][1]
            c, d = parts[1][first][0], parts[1][last][1]
            if not previous <= start <= a < b <= c < d <= end:
                raise ValueError("Invalid stage chronology")
            if gpu == 0:
                intervals.extend(((previous, a, "next"), (d, end, "head")))
            else:
                intervals.append((b, c, "next"))
            previous = end
        eligible[tid] = iter(intervals)

    # Count the union of copies minus kernels. A boundary may cut a DMA
    # interval, so subdivide at eligibility changes as well as launches.
    current = {t: next(seq, None) for t, seq in eligible.items()}
    active = iter(activities)
    op = next(active, None)
    totals = Counter()
    for start, end, owner in windows[gpu]:
        while op and op[1] <= start:
            op = next(active, None)
        edges = []
        while op and op[0] < end:
            a, b, source, _ = op
            if not start <= a <= b <= end:
                raise ValueError("Activity crosses expert boundary")
            kind = int(source is None)
            edges.extend(((a, kind, 1), (b, kind, -1)))
            op = next(active, None)
        for peer in owners - {owner}:
            span = current[peer]
            while span and span[0] < end:
                a, b, label = span
                if b > start:
                    kind = 2 if label == "next" else 3
                    edges.extend(((max(a, start), kind, 1), (min(b, end), kind, -1)))
                if b > end:
                    break
                span = next(eligible[peer], None)
            current[peer] = span
        previous = start
        busy = [0, 0, 0, 0]
        for stamp, kind, change in sorted(edges):
            if busy[0] and not busy[1] and stamp > previous:
                totals["exposed"] += stamp - previous
                if busy[2]:
                    totals["next"] += stamp - previous
                elif busy[3]:
                    totals["head"] += stamp - previous
            previous = stamp
            busy[kind] += change
    totals["unavailable"] = totals["exposed"] - totals["head"] - totals["next"]
    if totals["unavailable"] < 0:
        raise ValueError("Overlapping independent work")
    return totals


def second_stage_compute(windows, activities):
    """Count device kernel union by phase on GPU 1, which has no output head."""
    if not windows or len(windows) % 24:
        raise ValueError("Incomplete second stage")
    totals = Counter()
    cursor = index = 0
    for start, end, source, _ in activities:
        if source is not None:
            continue
        while index < len(windows) and start >= windows[index][1]:
            index += 1
        if index == len(windows):
            key = "tail"
        elif start >= windows[index][0]:
            key = "expert"
            if end > windows[index][1]:
                raise ValueError("Kernel crosses expert exit")
        else:
            if end > windows[index][0]:
                raise ValueError("Kernel crosses expert entry")
            key = "first" if index % 24 == 0 else "between"
        totals[key] += max(0, end - max(cursor, start))
        cursor = max(cursor, end)
    return totals


def analyze(path, reference):
    trial = json.loads((path.with_suffix("") / "interleaved.json").read_text())
    control = json.loads(reference.read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    rows = {"stage-pairs": 2, "stage-quartets": 4}.get(trial["tc_interleave"])
    width = len(runs[0]["lanes"]) if runs else 0
    if (trial != control or rows is None or len(runs) < 2
            or len(runs) != len(original) or trial["generate"] < 2):
        raise ValueError("Mismatched panels")
    steps = trial["generate"] - 1
    for run, baseline in zip(runs, original):
        if (len(run["lanes"]) != width or any(run["swap_bytes"]) or run["paired_steps"] != width // 2 * steps
                or run["cache_trial"] != baseline["cache_trial"]):
            raise ValueError("Wrong stage configuration")
        for lane, ref in zip(run["lanes"], baseline["lanes"], strict=True):
            if len(lane["tokens"]) != steps+1 or any(lane[k] != ref[k] for k in (
                    "tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks")):
                raise ValueError("Divergent lane")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = list(db.execute("""SELECT start,end,globalTid,text FROM NVTX_EVENTS
            WHERE text IN ('ifn_pair_step','ifn_stage_joint') ORDER BY start"""))
        windows = joint_windows(events, steps, width, rows=rows)
        bounds = events[0][0], max(r[1] for r in events)
        chunk = trial["decode_stage"]["chunk_mib"] << 20
        tiers = runs[1]["decode_expert_tiers"]
        activity = [[], []]
        for a, b, gpu, source, size in checked_stage_events(expert_events(db, bounds, True), tiers, chunk):
            activity[gpu].append((a, b, source, size))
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
            workers = set()
            if gpu == 1 and rows == 2 and width == 8 and runs[1].get("release_policy") == "early":
                workers = {t for _, _, t in windows[0]}
            data = gaps(windows[gpu], ops, spans, handoff_workers=workers)
            uploads = expert_uploads([(a, b) for a, b, _ in windows[gpu]], activity[gpu])
            if sum(r["pinned_bytes"] for r in uploads) != tiers[gpu]["staged_upload_bytes"]:
                raise ValueError("DMA outside callbacks")
            data["dma"] = {k: sum(row[k] for row in uploads) for k in ("exposed_s", "overlap_s")}
            other = other_work(events, windows, gpu, activity[gpu])
            if other["exposed"] != round(data["dma"]["exposed_s"] * 1e9):
                raise ValueError("Unreconciled exposed DMA")
            data["other_group_ns"] = other
            if gpu == 1:
                if any(t != windows[1][i - i % 24][2] for i, (_, _, t) in enumerate(windows[1])):
                    raise ValueError("Interleaved stage visits")
                data["compute_ns"] = second_stage_compute(windows[1], activity[1])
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
        return dict(transitions=width*steps, devices=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.sqlite, args.reference)))
