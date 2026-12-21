# SPDX-License-Identifier: Apache-2.0
"""Attribute two native 8192-row prefill passes without summing concurrent work."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from analyze_small_campaign import (analyze, device_spans, expert_events, expert_overlap,
                                    stage_activity, stage_transfers)


def measure(db, name, counters, pinned=False):
    spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? AND end>start", (name,)))
    if len(spans) != 1:
        raise ValueError(f"Expected one {name} span")
    a, b = spans[0]
    stages = list(db.execute("""
        SELECT start,end,text FROM NVTX_EVENTS
        WHERE text='stage' AND start>=? AND end<=? ORDER BY start""", (a, b)))
    if len(stages) != 48:
        raise ValueError("Expected 48 expert stage calls")
    phases = stage_activity(stages, device_spans(db, (a, b)), a, b)
    copies = db.execute("""
        SELECT start,end,copyKind,srcKind,dstKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? ORDER BY start""", (a, b))
    traffic = stage_transfers(stages, copies, a, b)
    events = expert_events(db, (a, b), whole=True) if pinned else expert_events(db, (a, b))
    windows, dma = expert_overlap(spans, events)
    if pinned and windows[0]["pageable_bytes"]:
        raise ValueError("Pageable expert DMA in pinned run")
    dma["both_devices_union"] = windows[0]
    for i, row in enumerate(dma["devices"]):
        if row["pinned_bytes"] + row["pageable_bytes"] != int(counters[f"gpu{i}"]):
            raise ValueError(f"Expert DMA mismatch for GPU {i}: {row}")
    detail = analyze(db, (a, b))
    if not detail["kernels"]:
        raise ValueError("Missing CUDA kernels")
    return dict(wall_s=detail["duration_s"], activity_s=detail["activity_s"],
                launches=sum(row[0] for row in detail["kernels"].values()),
                device=detail["devices"], idle_s=detail["idle_s"], phases=phases,
                transfer_bytes=traffic, expert=dma)


def summarize(root):
    lines = (root/"results").read_text().splitlines()
    pinned = any(line.startswith("packing_s=") for line in lines)
    rows = [dict(p.split("=", 1) for p in line.split()) for line in
            lines if line.startswith(("arm=before ", "arm=packed "))]
    if [r["arm"] for r in rows] != ["before", "packed"] or any(r["rows"] != "8192" for r in rows):
        raise ValueError("Expected a complete contiguous and packed comparison")
    with closing(sqlite3.connect((root/"trace.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        return {r["arm"]: measure(db, r["arm"], r, pinned) for r in rows}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
