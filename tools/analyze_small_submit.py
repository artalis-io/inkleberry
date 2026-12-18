#!/usr/bin/env python3
"""Attribute prompt DMA exposure or scalar decode idle to CUDA submission progress."""
import argparse
from bisect import bisect_left
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import (HIDDEN, LAYERS, TOP_K, device_spans, expert_events, expert_layouts,
                                    expert_uploads, resident_stripe_phases,
                                    stage_activity, stripe_post_windows)


def submission_gaps(span, copies, kernels):
    """Expand each kernel interval backwards to its host API return and entry.

    A kernel can start before its launch call returns. Never shorten
    the real kernel interval. Count the wall union across both devices.
    """
    running, submitted, invoked = [], [], []
    for start, end, entry, returned in kernels:
        if not (span[0] <= entry <= start <= end <= span[1] and entry <= returned <= span[1]):
            raise ValueError("Invalid kernel/launch correlation")
        running.append((start, end, None, 0))
        submitted.append((min(returned, start), end, None, 0))
        invoked.append((entry, end, None, 0))

    def exposed(intervals):
        combined = sorted(copies + intervals, key=lambda x: x[0])
        return expert_uploads([span], combined)[0]["exposed_s"]

    if not running or not copies:
        raise ValueError("Incomplete expert DMA or kernel trace")
    actual = exposed(running)
    pending = exposed(submitted)
    unissued = exposed(invoked)
    return dict(exposed_s=actual, no_launch_s=unissued, launching_s=pending - unissued,
                returned_s=actual - pending)


def owner_calls(db, interval):
    """Use only the scalar owner. Other threads may execute concurrently."""
    owners = list(db.execute("SELECT DISTINCT globalTid FROM NVTX_EVENTS WHERE text='ifn_scalar_step'"))
    if len(owners) != 1 or owners[0][0] is None:
        raise ValueError("Expected one scalar owner")
    return db.execute("""
        SELECT r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id=r.nameId
        WHERE r.globalTid=? AND r.end>? AND r.start<?""", (*owners[0], *interval))


def decode_gaps(interval, phases, events, owner=None):
    """Classify both-device idle by the furthest outstanding CUDA submission.

    Extend each activity back to API exit, then entry. A queued copy or
    kernel on either device takes precedence over an in-progress launch.
    This measures temporal association, not runnable work.
    """
    running, pending, invoked = [], [], []
    for start, end, entry, returned in events:
        if not (interval[0] <= entry <= start < end <= interval[1]
                and entry <= returned <= interval[1]):
            raise ValueError("Invalid decode submission timing")
        running.append((start, end))
        pending.append((min(returned, start), end))
        invoked.append((entry, end))
    if not running:
        raise ValueError("No decode device activity")

    def idle(rows):
        return {k: round(v["idle_s"] * 1e9) for k, v in
                stage_activity(phases, sorted(rows), *interval).items()}

    actual, queued, entering = map(idle, (running, pending, invoked))
    result = {}
    for key, ns in actual.items():
        if not 0 <= entering[key] <= queued[key] <= ns:
            raise ValueError("Unreconciled decode idle")
        if ns:
            result[key] = dict(idle_ns=ns, unissued_ns=entering[key],
                               in_api_ns=queued[key] - entering[key], returned_ns=ns - queued[key])
    if owner is not None:
        # Partition only unissued time. Give synchronization priority over
        # memory management and other runtime calls in case of nested APIs.
        groups = dict(sync_ns=[], memory_ns=[], other_api_ns=[])
        for a, b, name in owner:
            if not interval[0] <= a <= b <= interval[1]:
                raise ValueError("Invalid owner call")
            if name.startswith(("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize")):
                groups["sync_ns"].append((a, b))
            elif name.startswith(("cudaMemGetInfo", "cudaMalloc", "cudaFree")):
                groups["memory_ns"].append((a, b))
            else:
                groups["other_api_ns"].append((a, b))
        previous = entering
        for label, rows in groups.items():
            invoked.extend(rows)
            remaining = idle(invoked)
            for key, row in result.items():
                if not 0 <= remaining[key] <= previous[key]:
                    raise ValueError("Unreconciled owner contribution")
                row[label] = previous[key] - remaining[key]
            previous = remaining
        for key, row in result.items():
            row["outside_owner_api_ns"] = previous[key]
    return result


def decode_events(db, interval):
    """Match both legs of a staged peer copy to the same runtime call."""
    calls = {}
    for pid, cid, a, b in db.execute("""
            SELECT globalTid & ~16777215,correlationId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
            WHERE start>=? AND end<=?""", interval):
        if (pid, cid) in calls:
            raise ValueError("Ambiguous decode submission")
        calls[pid, cid] = a, b
    for table in ("KERNEL", "MEMCPY"):
        for pid, cid, a, b in db.execute(f"""
                SELECT globalPid,correlationId,start,end FROM CUPTI_ACTIVITY_KIND_{table}
                WHERE end>? AND start<?""", interval):
            if (pid, cid) not in calls:
                raise ValueError("Unmatched decode activity")
            yield a, b, *calls[pid, cid]


def decode_boundaries(steps, layers, attention, posts):
    """Layer markers cover entry only. Pair each with its own two callbacks."""
    if not steps or len(layers) != LAYERS * len(steps):
        raise ValueError("Incomplete scalar layer trace")
    cursor = steps[0][0]
    for i, ((a, b), (c, d), (e, f)) in enumerate(zip(layers, attention, posts, strict=True)):
        start, end = steps[i // LAYERS]
        if not max(start, cursor) <= a <= b <= c < d <= e < f <= end:
            raise ValueError("Invalid scalar layer sequence")
        if a < c:
            yield a, c, "prepare_attention"
        yield c, d, "attention"
        if d < e:
            yield d, e, "prepare_post"
        cursor = f


def refill_start(spans, selections, queries):
    """Split the lead to first DMA at router completion and first free-space query.

    Only the first query matters. Another GPU may query in parallel and
    the first call need not belong to the device that starts DMA first.
    """
    starts = [a for a, _ in queries]
    if starts != sorted(starts) or any(a >= b for a, b in queries):
        raise ValueError("Invalid memory query intervals")
    for start, first, kind in spans:
        if kind != "lead":
            continue
        i = bisect_left(selections, start)
        if i >= len(selections) or not start < selections[i] < first or (
                i + 1 < len(selections) and selections[i + 1] <= first):
            raise ValueError("Expected one selection before first DMA")
        selected = selections[i]
        j = bisect_left(starts, start)
        if j >= len(queries) or not selected <= starts[j] < first:
            raise ValueError("Missing or premature refill memory query")
        a, b = queries[j]
        yield start, selected, "select"
        if selected < a:
            yield selected, a, "until_query"
        yield a, min(b, first), "query"
        if b < first:
            yield b, first, "until_dma"


def refill_suffix(posts, events, products):
    """Match one cold gate/up and down wave per refilling scalar stripe.

    A stripe can start after its own DMA while the peer is still copying.
    Count only intersections with actual transfers, excluding inter-copy gaps.
    """
    copies = iter((a, b, d, src, n) for a, b, d, src, n in events if src is not None)
    products = iter(products)
    copy, product = next(copies, None), next(products, None)
    layouts = expert_layouts()
    visits = dual = early = tail = gap = overlap = 0
    for i, (start, end) in enumerate(posts):
        unit = sum(layouts[int(i % LAYERS >= 40)])
        size, ready = [0, 0], [0, 0]
        activity = []
        while copy and copy[0] < end:
            a, b, d, src, n = copy
            if d not in (0, 1) or src != 1 or n <= 0 or not max(start, ready[d]) <= a < b <= end:
                raise ValueError("Invalid staged stripe transfer")
            size[d] += n
            ready[d] = b
            activity.append((a, b, src, n))
            copy = next(copies, None)
        waves = [[], []]
        while product and product[0] < end:
            a, b, d, width = product
            if (d not in (0, 1) or not start <= a < b <= end or width < 1
                    or (waves[d] and waves[d][-1][1] > a)):
                raise ValueError("Invalid expert projection")
            waves[d].append((a, b, width))
            product = next(products, None)
        if sum(n for rows in waves for _, _, n in rows[::2]) != TOP_K:
            raise ValueError("Missing or repeated scalar picks")
        cold = []
        for d, rows in enumerate(waves):
            widths = [n for _, _, n in rows]
            if widths[::2] != widths[1::2] or len(rows) > (4 if size[d] else 2):
                raise ValueError("Expected paired gate/up and down per wave")
            if size[d]:
                if not rows or rows[-1][2] * unit != size[d] or rows[-2][0] < ready[d]:
                    raise ValueError("Cold projection does not match local expert uploads")
                cold.extend((a, b, None, 0) for a, b, _ in rows[-2:])
        if cold:
            visits += 1
            dual += all(size)
            delta = min(a for a, *_ in cold) - max(ready)
            early += delta < 0
            gap += max(0, delta)
            tail += max(b for _, b, *_ in cold) - max(ready)
            row, = expert_uploads([(start, end)], sorted(activity + cold, key=lambda x: x[0]))
            overlap += round(row["overlap_s"] * 1e9)
    if copy or product or not posts or len(posts) % LAYERS:
        raise ValueError("Incomplete scalar suffix trace")
    return dict(refills=visits, dual=dual, early=early, gap_ns=gap, tail_ns=tail, overlap_ns=overlap)


def decode(path, *, first_upload=False, suffix=False, owner=False):
    """Use a validated warm striped scalar trace with 1 MiB staging chunks."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        def ranges(name):
            return list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (name,)))

        steps = ranges("ifn_scalar_step")
        posts = ranges("ifn_stage_decode_post")
        attention = ranges("ifn_stage_device_attention")
        if not steps or any(a >= b for a, b in steps) or any(x[1] > y[0] for x, y in zip(steps, steps[1:])):
            raise ValueError("Incomplete scalar decode trace")
        interval = steps[0][0], steps[-1][1]
        uploads = ((a, b) for a, b, _, kind, _ in expert_events(db, interval, staged=True)
                   if kind is not None)
        spans = list(stripe_post_windows(posts, uploads))
        kernels = db.execute("""
            SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""", interval)
        phases = list(resident_stripe_phases(spans, kernels))
        phases.extend(row for row in spans if row[2] != "no_upload")
        phases.extend(decode_boundaries(steps, ranges("ifn_stage_layer"), attention, posts))
        for name in ("head", "handoff"):
            phases.extend((a, b, name) for a, b in ranges("ifn_stage_" + name))
        phases.extend((a, b, "between_steps") for (_, a), (b, _) in zip(steps, steps[1:]) if b > a)
        result = decode_gaps(interval, sorted(phases), decode_events(db, interval),
                             owner_calls(db, interval) if owner else None)
        report = dict(steps=len(steps), phases=result)
        if suffix:
            rows = db.execute("""
                SELECT k.start,k.end,k.deviceId,k.gridX,k.gridY,k.gridZ
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE s.value='ifn_small_exact_expert_linear' AND k.start>=? AND k.end<=?
                ORDER BY k.start""", interval)
            products = ((a, b, d, min(x, y) if z == 1 and max(x, y) == HIDDEN // 2 else 0)
                        for a, b, d, x, y, z in rows)
            report["suffix"] = refill_suffix(posts, expert_events(db, interval, staged=True), products)
        if first_upload:
            selections = [r[0] for r in db.execute("""
                SELECT k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE s.value='ifn_small_select_resident' ORDER BY k.end""")]
            queries = list(db.execute("""
                SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                WHERE s.value GLOB 'cudaMemGetInfo*' ORDER BY r.start"""))
            lead = list(refill_start(spans, selections, queries))
            groups = stage_activity(lead, device_spans(db, interval), *interval)
            first = {k: groups[k] for k in ("select", "until_query", "query", "until_dma") if k in groups}
            if (not first or sum(round(v["idle_s"] * 1e9) for v in first.values())
                    != result.get("lead", {}).get("idle_ns", 0)
                    or sum(round(v["wall_s"] * 1e9) for v in first.values())
                    != sum(b - a for a, b, label in spans if label == "lead")):
                raise ValueError("Unreconciled lead to first DMA")
            report["first_upload"] = first
        return report


def analyze(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_prompt' ORDER BY start"))
        if not spans:
            raise ValueError("No prompt ranges")
        for span in spans:
            launches = {}
            for i, a, b in db.execute("""
                    SELECT correlationId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
                    WHERE start>=? AND end<=?""", span):
                if i in launches:
                    raise ValueError("Ambiguous CUDA runtime correlation")
                launches[i] = a, b
            kernels = db.execute("""
                SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start>=? AND end<=?""", span)
            elements = 4608 * 2304
            sizes = (elements // 32, elements // 16, elements // 8, elements // 2, elements, elements * 2)
            copies = list(db.execute("""
                SELECT start,end,srcKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=? AND bytes IN (?,?,?,?,?,?)
                AND (copyKind=1 OR (copyKind=10 AND srcKind=1 AND dstKind=2))""", (*span, *sizes)))
            yield submission_gaps(span, copies, ((a, b, *launches[i]) for a, b, i in kernels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--decode", action="store_true", help="Classify idle in staged striped scalar decode")
    parser.add_argument("--first-upload", action="store_true", help="Split striped decode lead at memory query")
    parser.add_argument("--suffix", action="store_true", help="Measure cold scalar projections during peer uploads")
    parser.add_argument("--owner", action="store_true", help="Split unissued time by scalar owner CUDA calls")
    args = parser.parse_args()
    if args.owner and not args.decode:
        parser.error("--owner requires --decode")
    if args.suffix and not args.decode:
        parser.error("--suffix requires --decode")
    if args.first_upload and not args.decode:
        parser.error("--first-upload requires --decode")
    print(json.dumps(decode(args.sqlite, first_upload=args.first_upload, suffix=args.suffix, owner=args.owner)
                     if args.decode else list(analyze(args.sqlite)), indent=2))
