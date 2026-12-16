#!/usr/bin/env python3
"""Compare CUDA timelines for the matched 21,800-token Small prompt panel."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import expert_events, expert_overlap, utilization
from analyze_small_prefill import activity_seconds
from benchmark_small_maya import pinned_startup, requests, summarize


def packed_events(db, interval):
    # ef17e5a copy_in, host_contig layout. Portable pinned H2D on the
    # second device can be reported as copyKind 10 with a host source.
    return db.execute("""
        SELECT start,end,deviceId,NULL,0 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,deviceId,srcKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? AND bytes IN (17915904,23307264)
        AND srcKind=1 AND dstKind=2 AND copyKind IN (1,10)
        ORDER BY 1""", interval * 2)


def timeline(db, interval, events, seconds):
    start, end = interval
    wall = (end - start) / 1e9
    if not (wall > 0 and abs(wall - seconds) < 0.01):
        raise ValueError("Inconsistent request timer and NVTX range")
    activity = activity_seconds(db, interval)
    (uploads,), copies = expert_overlap([interval], events(db, interval))
    kernels = utilization(db.execute("""
        SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start>=? AND end<=? ORDER BY start""", interval), start, end)
    if abs(sum(kernels["active_s"]) - kernels["simultaneous_s"]
           - activity["kernel_only"] - activity["overlap"]) > 1e-8:
        raise ValueError("Inconsistent kernel union")
    if (any(d["pinned_bytes"] + d["pageable_bytes"] <= 0 for d in copies["devices"])
            or uploads["exposed_s"] > activity["copy_only"] + 1e-8):
        raise ValueError("Incomplete expert timeline")
    return dict(wall_s=wall, activity=activity, uploads=uploads, copies=copies, kernels=kernels)


def analyze(path, label, runs):
    maya = label == "maya_prompt"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        spans = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (label,)).fetchall()
        if len(spans) != len(runs) or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Expected distinct prompt ranges")
        rows = []
        for span, run in zip(spans, runs, strict=True):
            row = timeline(db, span, packed_events if maya else expert_events,
                           run["prefill_s" if maya else "prefill_seconds"])
            if maya:
                # Reject a different packing or partial registration instead
                # of silently dropping a substantial fraction of transfers.
                total, = db.execute("""
                    SELECT sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start>=? AND end<=? AND srcKind IN (0,1) AND dstKind=2
                    AND copyKind IN (1,10)""", span).fetchone()
                if row["uploads"]["pinned_bytes"] < 0.99 * total:
                    raise ValueError("Incomplete Maya packed-slot coverage")
            else:
                for gpu, dev in enumerate(row["copies"]["devices"]):
                    if dev["pinned_bytes"] + dev["pageable_bytes"] != run["prefill_expert_tiers"][gpu]["expert_upload_bytes"]:
                        raise ValueError("Expert trace and Inkleberry per-device counters differ")
            rows.append(row)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inkleberry", type=Path, help="directory with long21800.sqlite and long21800/generation.json")
    parser.add_argument("maya", type=Path, help="directory with trace.sqlite and run.log")
    parser.add_argument("stdin", type=Path, help="actual Maya stdin commands used for the capture")
    args = parser.parse_args()
    report = json.loads((args.inkleberry / "long21800/generation.json").read_text())
    if (report.get("generate") != 1 or report.get("prompt_turnover") is not True
            or report.get("cache", {}).get("no_peer_access") is not True
            or len(report["runs"]) != 7 or len(set(map(tuple, report["prompts"]))) != 7
            or list(map(len, report["prompts"])) != [21800] * 7):
        raise ValueError("Expected seven distinct single-output requests")
    commands = "".join(line + "\n" for line in requests(report, 1)) + "QUIT\n"
    if args.stdin.read_bytes() != commands.encode():
        raise ValueError("Maya stdin and Inkleberry token IDs differ")
    with (args.maya / "run.log").open() as stream:
        maya = summarize(report, 1, pinned_startup(stream), 0)
    if any(x["tokens"] != y["tokens"] for x, y in zip(maya, report["runs"], strict=True)):
        raise ValueError("Different first predictions")
    print(json.dumps(dict(inkleberry=analyze(args.inkleberry / "long21800.sqlite", "ifn_prompt", report["runs"]),
                          maya=analyze(args.maya / "trace.sqlite", "maya_prompt", maya))))


if __name__ == "__main__":
    main()
