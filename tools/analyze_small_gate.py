#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the 24/24 Small peer gate schedule in a warm scalar Nsight capture."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median

from inkling2_small_reference import LAYERS


def gate_schedule(windows, launches, copies, packed):
    """Report signed slack at the query boundary and time until attention clipping."""
    if not windows or len(windows) % LAYERS:
        raise ValueError("Missing or incomplete attention steps")
    grid = 1740 if packed else 1536  # Four rows per CTA, plus 768 relative and 48 sink rows.
    width = 4 * grid * 4
    count = 5 if packed else 7
    if len(launches) != len(windows) * count or len(copies) != len(windows) * 2:
        raise ValueError("Incomplete peer gate launches or transfers")
    slack, key_lead = [], []
    key_start = key_to_query = 0
    exposed = side = peer = previous = 0
    for i, (start, end) in enumerate(windows):
        owner = int(i % LAYERS >= LAYERS // 2)
        rows = launches[i * count:(i + 1) * count]
        if start < previous or not all(start <= a < b <= end for a, b, _, _ in rows):
            raise ValueError("Misplaced peer gate launch")
        previous = end
        kv = [(a, b) for a, b, gpu, x in rows if gpu == owner and x == 256]
        if len(kv) != 2 or kv[0][1] > kv[1][0]:
            raise ValueError("Invalid owner K/V projection pair")
        events = {(gpu, x): (a, b) for a, b, gpu, x in rows if x != 256}
        expected = {(owner, 1536), (1 - owner, grid), (owner, 0)}
        if not packed:
            expected.update(((owner, 192), (owner, 12)))
        if set(events) != expected:
            raise ValueError("Unexpected peer gate geometry")
        query_start, query_end = events[owner, 1536]
        if kv[1][1] > query_start:
            raise ValueError("Query precedes owner value completion")
        gate_start, gate_end = events[1 - owner, grid]
        clip, _ = events[owner, 0]
        a, b, gpu, kind, size = copies[2 * i]
        c, d, dst, second, n = copies[2 * i + 1]
        if ((gpu, kind, size, dst, second, n) != (1 - owner, 2, width, owner, 10, width)
                or not gate_end <= a < b <= c < d <= clip or query_end > c):
            raise ValueError("Invalid peer gate return")
        if not packed:
            r, s = events[owner, 192]
            u, v = events[owner, 12]
            if not query_end <= r < s <= c < d <= u < v <= clip:
                raise ValueError("Invalid local side projections")
            side += s - r + v - u
        key_lead.append(gate_start - kv[0][0])
        key_start += kv[0][0] - start
        key_to_query += query_end - kv[0][0]
        slack.append(query_end - b)
        exposed += clip - query_end
        peer += gate_end - gate_start
    steps = len(windows) // LAYERS
    return dict(steps=steps, calls=len(slack), late_returns=sum(x < 0 for x in slack),
                key_ahead=sum(x > 0 for x in key_lead), median_key_lead_us=median(key_lead) / 1000,
                entry_to_key_ms=key_start / steps / 1e6, key_to_query_end_ms=key_to_query / steps / 1e6,
                median_slack_us=median(slack) / 1000, payload_per_leg_per_step=width * LAYERS,
                peer_projection_ms=peer / steps / 1e6, local_side_ms=side / steps / 1e6,
                query_end_to_clip_ms=exposed / steps / 1e6)


def replay(path, packed):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        windows = list(db.execute("""
            SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_stage_device_attention' ORDER BY start"""))
        steps = list(db.execute("""
            SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_scalar_step' ORDER BY start"""))
        if len(windows) != len(steps) * LAYERS or any(
                not steps[i // LAYERS][0] <= a < b <= steps[i // LAYERS][1]
                for i, (a, b) in enumerate(windows)):
            raise ValueError("Unexpected attention calls per scalar step")
        launches = list(db.execute("""
            SELECT k.start,k.end,k.deviceId,
                   CASE WHEN s.value='ifn_small_clip_one' THEN 0 ELSE k.gridX END
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE s.value='ifn_small_clip_one' OR
                (s.value='ifn_cuda_linear_bf16_nosmem_t_kernel' AND k.gridX IN (256,1536,1740,192,12))
            ORDER BY k.start"""))
        copies = list(db.execute("""
            SELECT start,end,deviceId,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE bytes IN (24576,27840) ORDER BY start"""))
        return gate_schedule(windows, launches, copies, packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(args.trace, args.packed), indent=2))
