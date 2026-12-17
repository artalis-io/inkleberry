#!/usr/bin/env python3
"""Measure dispatch opportunities during expert DMA in a two-owner Small trace."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import VOCAB, expert_events, stage_continuation


def intersections(copies, windows):
    """Measure fixed-timeline intersections. A window cannot use more than its work."""
    wall = overlap = useful = count = 0
    index = previous = 0
    for start, end, limit in sorted(windows):
        if not previous <= start <= end or limit < 0:
            raise ValueError("Invalid or conflicting ready windows")
        previous = end
        wall += end - start
        while index < len(copies) and copies[index][1] <= start:
            index += 1
        busy = 0
        j = index
        while j < len(copies) and copies[j][0] < end:
            a, b = copies[j]
            busy += min(end, b) - max(start, a)
            j += 1
        overlap += busy
        useful += min(limit, busy)
        count += busy > 0
    return dict(windows=len(windows), with_dma=count, wait_ns=wall,
                intersect_ns=overlap, capped_ns=useful)


def readiness(lanes, heads, copies, steps, attention):
    """Stage switch occurs after the handoff copy and inside the head callback."""
    if len(lanes) != 2 or len(heads) != 2 * steps or steps < 1:
        raise ValueError("Need one output projection per transition on two lanes")
    for spans in copies:
        cursor = 0
        for a, b in spans:
            if not cursor <= a < b:
                raise ValueError("Overlapping expert copies")
            cursor = b
    callbacks, second, first = [], [], []
    for lane in lanes:
        if len(lane) != steps * 4:
            raise ValueError("Incomplete stage timeline")
        previous = None
        for i in range(0, len(lane), 4):
            start, sent, resume, head = lane[i:i+4]
            if not start < sent <= resume < head[0] < head[1]:
                raise ValueError("Out-of-order stage")
            if previous is not None:
                first.append((previous, start, start - previous))
            second.append((sent, resume, attention[resume]))
            callbacks.append(head)
            previous = head[1]
    waits = []
    for (begin, end), (a, b) in zip(sorted(callbacks), heads, strict=True):
        if not begin <= a < b <= end:
            raise ValueError("Head kernel outside callback")
        waits.append((begin, a, b - a))
    return dict(head=intersections(copies[0], waits), next_step=intersections(copies[0], first),
                after_transfer=intersections(copies[1], second),
                head_kernel_ns=sum(b - a for a, b in heads),
                dma_ns=[sum(b - a for a, b in spans) for spans in copies])


def attention_work(windows, kernels):
    """Count device work before the first post, excluding host wait and gaps."""
    result = {}
    index = prior = 0
    for start, end in sorted(windows):
        if not prior <= start < end:
            raise ValueError("Invalid attention window")
        prior = end
        while index < len(kernels) and kernels[index][1] <= start:
            index += 1
        busy = 0
        cursor = start
        while index < len(kernels) and kernels[index][0] < end:
            a, b = kernels[index]
            if not start <= a < b <= end:
                raise ValueError("Kernel crosses attention window")
            busy += max(0, b - max(a, cursor))
            cursor = max(cursor, b)
            index += 1
        if not busy:
            raise ValueError("Missing second-stage attention kernels")
        result[start] = busy
    return result


def analyze(path, reference):
    checked = stage_continuation(path, reference)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = list(db.execute("""SELECT start,end,globalTid,text FROM NVTX_EVENTS
            WHERE text IN ('ifn_stage_layer','ifn_stage_handoff','ifn_stage_head') ORDER BY start"""))
        lanes = {}
        for a, b, tid, name in events:
            lane = lanes.setdefault(tid, [])
            if name == "ifn_stage_layer":
                lane.append(a)
            elif name == "ifn_stage_handoff":
                lane.append(b)
            else:
                lane.append((a, b))
        # stage_continuation already validated the 24 / handoff / 24 / head order.
        marks = [[v for i, v in enumerate(lane) if i % 50 in (0, 24, 25, 49)]
                 for lane in lanes.values()]
        windows = []
        for lane, tid in zip(marks, lanes, strict=True):
            posts = [r[0] for r in db.execute("""SELECT start FROM NVTX_EVENTS
                WHERE text='ifn_stage_decode_post' AND globalTid=? ORDER BY start""", (tid,))]
            windows.extend(zip(lane[2::4], posts[24::48], strict=True))
        kernels = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE deviceId=1 ORDER BY start"""))
        attention = attention_work(windows, kernels)
        interval = events[0][0], max(b for _, b, _, _ in events)
        heads = list(db.execute("""SELECT k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName WHERE k.deviceId=0 AND k.gridX=? AND k.gridY=1
            AND s.value='ifn_cuda_linear_bf16_nosmem_t_kernel'
            AND k.start>=? AND k.end<=? ORDER BY k.start""", ((VOCAB + 3) // 4, *interval)))
        copies = [[], []]
        payload = [0, 0]
        for a, b, d, kind, n in expert_events(db, interval, True):
            if kind is not None:
                copies[d].append((a, b))
                payload[d] += n
        if payload != [r["pinned_bytes"] + r["pageable_bytes"] for r in checked["overlap"]["devices"]]:
            raise ValueError("Unreconciled upload bytes")
        result = readiness(marks, heads, copies, checked["steps_per_lane"], attention)
        return dict(result, attention_kernel_ns=sum(attention.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.reference), indent=2))
