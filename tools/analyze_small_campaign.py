#!/usr/bin/env python3
"""Attribute Nsight time and transfers to marked Small phases, without summing overlap."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from statistics import median

from analyze_small_prefill import activity_seconds
from benchmark_small_campaign import check_solo_stripe, summarize, turnover_identity
from inkling2_small_reference import EXPERTS, HIDDEN, LAYERS, TOP_K, VOCAB


def utilization(rows, start, end):
    """Union of sorted time intervals per device, plus intervals busy on both."""
    last = [start, start]
    busy = [0, 0]
    both = 0
    for a, b, gpu in rows:
        if gpu not in (0, 1) or not start <= a <= b <= end:
            raise ValueError("Unexpected device or activity interval")
        left = max(a, last[gpu])
        busy[gpu] += max(b - left, 0)
        both += max(min(b, last[1 - gpu]) - left, 0)
        last[gpu] = max(last[gpu], b)
    return dict(active_s=[t / 1e9 for t in busy], simultaneous_s=both / 1e9)


def direction(kind, source, dest):
    if kind == 1 or (kind, source, dest) == (10, 1, 2):
        return "h2d"
    if kind == 2:
        return "d2h"
    if (kind, source, dest) == (10, 2, 2):
        return "peer"
    if kind == 8:
        return "d2d"
    raise ValueError((kind, source, dest))


def idle_attribution(events, start, end):
    """Sweep half-open CUDA intervals. Attribute only gaps in device work."""
    active = Counter()
    idle = Counter()
    previous = start
    for time, delta, label in events:
        if not previous <= time <= end:
            raise ValueError("Unordered or out-of-range event")
        if time > previous and not active["device"]:
            owner = next(iter(active), "outside_runtime") if len(active) <= 1 else "multiple_runtime"
            idle[owner] += time - previous
        active[label] += delta
        if active[label] < 0:
            raise ValueError("Unmatched interval end")
        if not active[label]:
            del active[label]
        previous = time
    if active:
        raise ValueError("Incomplete trace intervals")
    idle["outside_runtime"] += end - previous
    return {k: v / 1e9 for k, v in idle.most_common()}


def stage_activity(ranges, activities, start, end):
    """Intersect the device union with non-overlapping synchronous callback spans."""
    from collections import defaultdict
    stages = defaultdict(Counter)
    spans = []
    cursor = start
    for a, b, label in ranges:
        if not cursor <= a < b <= end:
            raise ValueError("Nested, overlapping or incomplete prompt callbacks")
        spans.extend(((cursor, a, "before_" + label), (a, b, label)))
        stages[label]["calls"] += 1
        cursor = b
    spans.append((cursor, end, "tail"))
    for a, b, label in spans:
        stages[label]["wall_ns"] += b - a

    # Credit each nanosecond to the first covering device event only.
    index = 0
    busy_until = previous = start
    for a, b in activities:
        if not previous <= a <= b <= end:
            raise ValueError("Unordered or incomplete CUDA activity")
        previous = a
        left = max(a, busy_until)
        while left < b:
            while spans[index][1] <= left:
                index += 1
            _, right, label = spans[index]
            stages[label]["active_ns"] += min(b, right) - left
            left = min(b, right)
        busy_until = max(busy_until, b)
    return {name: dict(calls=row["calls"], wall_s=row["wall_ns"] / 1e9,
                       idle_s=(row["wall_ns"] - row["active_ns"]) / 1e9)
            for name, row in stages.items()}


def stage_transfers(ranges, copies, start, end):
    """Count each transfer once. Keep boundary crossings separate from callback traffic."""
    from collections import defaultdict
    totals = defaultdict(Counter)
    cursor = start
    for a, b, _ in ranges:
        if not cursor <= a < b <= end:
            raise ValueError("Invalid callback range")
        cursor = b
    index = 0
    previous = start
    for a, b, kind, src, dst, size in copies:
        if not previous <= a <= b <= end or size < 0:
            raise ValueError("Invalid copy event")
        previous = a
        while index < len(ranges) and ranges[index][1] <= a:
            index += 1
        label = "tail"
        if index < len(ranges):
            left, right, label = ranges[index]
            if a < left:
                label = "before_" + label if b <= left else "crossing"
            elif b > right:
                label = "crossing"
        totals[label][direction(kind, src, dst)] += size
    return dict(totals)


def expert_uploads(spans, activities):
    """Union across both GPUs in each synchronous expert callback.

    Activities are (start, end, source, bytes). A null source denotes a
    kernel. Supply only H2D copies matching expert weight or scale banks.
    Reject boundary crossings rather than misassign bytes.
    """
    totals = [Counter() for _ in spans]
    cursor = 0
    for start, end in spans:
        if not cursor <= start < end:
            raise ValueError("Invalid expert spans")
        cursor = end
    index = previous = 0
    until = dict(kernel=0, upload=0, either=0)
    for start, end, source, size in activities:
        if not previous <= start <= end:
            raise ValueError("Invalid activity order")
        previous = start
        while index < len(spans) and start >= spans[index][1]:
            index += 1
        if index == len(spans):
            break
        left, right = spans[index]
        if end <= left:
            continue
        if start < left or end > right:
            raise ValueError("Activity crosses expert boundary")
        row = totals[index]
        if source is not None:
            if source not in (0, 1) or size <= 0:
                raise ValueError("Invalid upload")
            row["pinned" if source else "pageable"] += size
        for group in ("kernel" if source is None else "upload", "either"):
            row[group] += max(0, end - max(start, until[group]))
            until[group] = max(until[group], end)
    return [dict(pageable_bytes=r["pageable"], pinned_bytes=r["pinned"],
                 exposed_s=(r["either"] - r["kernel"]) / 1e9,
                 overlap_s=(r["upload"] + r["kernel"] - r["either"]) / 1e9)
            for r in totals]


def expert_overlap(spans, activities):
    """Separate overlap on the upload destination from work on its peer.

    Return the original per-callback wall unions alongside per-device
    unions. Only the latter can overlap each other. The intersection
    follows by inclusion-exclusion, without adding GPU times to wall time.
    """
    devices = [[], []]

    def collect():
        for start, end, gpu, source, size in activities:
            if gpu not in (0, 1):
                raise ValueError("Unexpected expert upload device")
            event = start, end, source, size
            devices[gpu].append(event)
            yield event

    windows = expert_uploads(spans, collect())
    totals = []
    for device in devices:
        rows = expert_uploads(spans, device)
        fields = ("pinned_bytes", "pageable_bytes", "exposed_s", "overlap_s")
        totals.append({k: sum(row[k] for row in rows) for k in fields})

    # Nsight timestamps have integer nanosecond resolution.
    busy = [round((d["exposed_s"] + d["overlap_s"]) * 1e9) for d in totals]
    union = sum(round((r["exposed_s"] + r["overlap_s"]) * 1e9) for r in windows)
    both = sum(busy) - union
    if not 0 <= both <= min(busy):
        raise ValueError("Inconsistent device upload union")
    return windows, dict(devices=totals, simultaneous_upload_s=both / 1e9)


def expert_layouts():
    # Down has 2304 rows, gate/up twice that. NVFP4 packs two
    # weights per byte, MXFP8 one. Scale blocks hold 16 or 32
    # weights. A size threshold would include cold router loads.
    n = HIDDEN * 2304
    return ((n, n // 8, n // 2, n // 16), (2 * n, n // 16, n, n // 32))


def staged_histogram(tier, chunk):
    """Expected pinned DMA sizes for whole pinned banks plus tiled pageable banks."""
    direct = tier["pinned_upload_bytes"]
    total = tier["expert_upload_bytes"]
    mx = tier["mxfp8_upload_bytes"]
    pinned_mx = tier["mxfp8_pinned_upload_bytes"]
    if chunk != 1 << 20 or tier["staged_upload_bytes"] != total - direct:
        raise ValueError("Incomplete decode staging")
    counts = Counter()
    for banks, size, pinned in zip(expert_layouts(), (total - mx, mx),
                                   (direct - pinned_mx, pinned_mx), strict=True):
        if not 0 <= pinned <= size or pinned % sum(banks) or size % sum(banks):
            raise ValueError("Invalid staged expert totals")
        whole = pinned // sum(banks)
        tiled = (size - pinned) // sum(banks)
        for bank in banks:
            tiles, tail = divmod(bank, chunk)
            counts[bank] += whole
            counts[chunk] += tiled * tiles
            if tail:
                counts[tail] += tiled
    return +counts


def checked_stage_events(events, tiers, chunk):
    expected = [staged_histogram(t, chunk) for t in tiers]
    actual = [Counter(), Counter()]
    for row in events:
        _, _, gpu, source, size = row
        if source is not None:
            if source != 1 or gpu not in (0, 1):
                raise ValueError("Unexpected staged DMA source or destination")
            actual[gpu][size] += 1
        yield row
    if actual != expected:
        raise ValueError("Staged transfer histogram disagrees with decode counters")


def expert_events(db, interval, staged=False, *, whole=False):
    sizes = {size for layout in expert_layouts() for size in layout}
    if whole:
        sizes = {sum(layout) for layout in expert_layouts()}
    if staged:
        chunk = 1 << 20
        sizes |= {size % chunk for size in sizes if size % chunk} | {chunk}
    params = ",".join("?" for _ in sizes)
    return db.execute("""
        SELECT start,end,deviceId,NULL,0 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,deviceId,srcKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? AND bytes IN (""" + params + """)
        AND (copyKind=1 OR (copyKind=10 AND srcKind=1 AND dstKind=2))
        ORDER BY 1""", (*interval, *interval, *sizes))


def expert_trace(db, interval, spans):
    return expert_overlap(spans, expert_events(db, interval))


def pair_projection_timing(spans, events, projections):
    """Partition projection wall time around each callback's expert DMA window."""
    uploads = iter((a, b) for a, b, _, source, _ in events if source is not None)
    kernels = iter(projections)
    upload, kernel = next(uploads, None), next(kernels, None)
    totals = Counter()
    for start, end in spans:
        left, right = end, start
        while upload and upload[0] < end:
            a, b = upload
            if not start <= a < b <= end:
                raise ValueError("Expert DMA outside paired callback")
            left, right = min(a, left), max(b, right)
            upload = next(uploads, None)
        until = start
        while kernel and kernel[0] < end:
            a, b = kernel
            if not start <= a < b <= end:
                raise ValueError("Projection outside paired callback")
            a = max(a, until)
            until = max(until, b)
            if left < right:
                totals["before"] += max(0, min(b, left) - a)
                totals["inside"] += max(0, min(b, right) - max(a, left))
                totals["after"] += max(0, b - max(a, right))
            else:
                totals["no_upload"] += max(0, b - a)
            kernel = next(kernels, None)
    if upload or kernel:
        raise ValueError("Unattributed paired activity")
    return {key: totals[key] / 1e9 for key in ("before", "inside", "after", "no_upload")}


def pair_refill_timing(spans, events):
    """Report source costs and elapsed upload windows within joint callbacks."""
    payload = Counter()
    duration = Counter()
    skew = []
    first = []
    elapsed = 0
    uploads = iter(row for row in events if row[3] is not None)
    row = next(uploads, None)
    for left, right in spans:
        if row is None or row[0] >= right:
            continue
        begin = row[0]
        last = {}
        while row and row[0] < right:
            a, b, gpu, pinned, size = row
            if not left <= a < b <= right or gpu not in (0, 1) or pinned not in (0, 1):
                raise ValueError("Invalid pair refill interval")
            payload[pinned] += size
            duration[pinned] += b - a
            last[gpu] = max(last.get(gpu, 0), b)
            row = next(uploads, None)
        first.append(begin - left)
        elapsed += max(last.values()) - begin
        if len(last) == 2:
            skew.append(abs(last[0] - last[1]))
    if row:
        raise ValueError("Unattributed pair refill")
    return dict(callbacks=len(first), dual=len(skew), window_s=elapsed / 1e9,
                median_first_us=median(first) / 1000 if first else None,
                median_skew_us=median(skew) / 1000 if skew else None,
                **{name: dict(bytes=payload[i], cumulative_s=duration[i] / 1e9)
                   for i, name in enumerate(("pageable", "pinned"))})


def striped_handoff(rows, local_sum=False):
    """Measure one striped callback. Check the declared peer protocol."""
    peers = [(a, b, size) for a, b, kind, size in rows if kind == "peer"]
    if len(peers) != (3 if local_sum else 4):
        raise ValueError("Unexpected peer copy count")
    (start, _, inputs), (_, _, routes), (ret, stop, outputs) = peers[0], peers[1], peers[-1]
    width = HIDDEN * 4
    route_bytes = (2 * TOP_K + 1) * 4  # IDs, coefficients and missing mask
    if inputs <= 0 or inputs % width or routes != inputs // width * route_bytes:
        raise ValueError("Invalid striped input")
    if local_sum:
        if outputs != inputs:
            raise ValueError("Invalid stripe sum size")
    else:
        order = peers[2][2]
        if order <= 0 or order % 4 or outputs != order // 4 * width or outputs > inputs * TOP_K:
            raise ValueError("Invalid striped extent")
    ends = [b for _, b, kind, size in rows if kind == "d2h" and size == routes]
    if len(ends) != 1 or not ends[0] <= start:
        raise ValueError("Missing or ambiguous route packet")
    # Only count time with no other recorded CUDA work. Multiple streams
    # may overlap, so subtract the union clipped to each interval.
    def uncovered(left, right, skip=None):
        cursor = left
        free = 0
        for a, b, kind, size in rows:
            if a >= right:
                break
            if (a, b, kind, size) == skip or b <= cursor:
                continue
            free += max(a - cursor, 0)
            cursor = min(b, right)
        return free + right - cursor

    return dict(route_gap_ns=uncovered(ends[0], start), return_ns=stop-ret,
                exposed_return_ns=uncovered(ret, stop, (ret, stop, "peer", outputs)),
                input_bytes=inputs, return_bytes=outputs)


def striped_summary(spans, events, local_sum=False, prefetch=False):
    totals = Counter()
    events = iter(events)
    row = next(events, None)
    for left, right in spans:
        while row and row[1] <= left:
            row = next(events, None)
        rows = []
        while row and row[0] < right:
            a, b, kind, src, dst, size = row
            # Rows are ordered by start. A short descriptor transfer
            # can finish before the boundary behind a longer upload.
            if prefetch and b <= left:
                row = next(events, None)
                continue
            # Weight DMA may cross the callback start, but the join
            # precedes routing. No such transfer can span callback end.
            if prefetch and a < left < b and kind is not None and direction(kind, src, dst) == "h2d":
                a = left
            if not left <= a <= b <= right:
                raise ValueError("Activity crosses striped callback")
            rows.append((a, b, direction(kind, src, dst) if kind is not None else "kernel", size))
            row = next(events, None)
        totals.update(striped_handoff(rows, local_sum))
    return dict(totals)


def device_intervals(db, interval):
    return db.execute("""
        SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        ORDER BY 1""", interval * 2)


def device_activity(db, interval):
    return utilization(device_intervals(db, interval), *interval)


def device_spans(db, interval):
    return ((a, b) for a, b, _ in device_intervals(db, interval))


def analyze(db, interval, striped=False, local_sum=False, prefetch=False):
    activity = activity_seconds(db, interval)
    devices = device_activity(db, interval)
    duration = (interval[1] - interval[0]) / 1e9
    if abs(sum(devices["active_s"]) - devices["simultaneous_s"] + activity["neither"] - duration) > 1e-6:
        raise ValueError("Inconsistent device occupancy")
    events = []
    for a, b, label in db.execute("""
        SELECT start,end,'device' FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,'device' FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        UNION ALL
        SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME k JOIN StringIds s ON s.id=k.nameId
        WHERE k.start<? AND k.end>?""", interval * 2 + interval[::-1]):
        if b > a:
            events.extend(((max(a, interval[0]), 1, label), (min(b, interval[1]), -1, label)))
    gaps = idle_attribution(sorted(events), *interval)
    if abs(sum(gaps.values()) - activity["neither"]) > 1e-6:
        raise ValueError("Inconsistent gap accounting")
    kernels = {name: [count, ns / 1e6] for name, count, ns in db.execute("""
        SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
        GROUP BY 1 ORDER BY 3 DESC""", interval)}
    # Keep the actual specialization. The same short name covers NVFP4,
    # MXFP8, different tile widths and both prefill and decode.
    expert_grids = [dict(kernel=name, blocks_x=x, launches=count, tiles=tiles, seconds=ns / 1e9)
                    for name, x, count, tiles, ns in db.execute("""
        SELECT s.value,k.gridX,count(*),sum(k.gridY),sum(k.end-k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
        WHERE k.start>=? AND k.end<=? AND (s.value LIKE '%ifn_small_exact_expert_linear<%'
        OR s.value LIKE '%ifn_shared_projection<%')
        GROUP BY 1,2 ORDER BY 5 DESC""", interval)]
    api = {name: [count, ns / 1e6] for name, count, ns in db.execute("""
        SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME k
        JOIN StringIds s ON s.id=k.nameId WHERE k.start>=? AND k.end<=?
        GROUP BY 1 ORDER BY 3 DESC""", interval)}
    transfers = Counter()
    copies = []
    for gpu, kind, src, dst, count, size, ns in db.execute("""
        SELECT deviceId,copyKind,srcKind,dstKind,count(*),sum(bytes),sum(end-start)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        GROUP BY 1,2,3,4 ORDER BY 1,2,3,4""", interval):
        label = direction(kind, src, dst)
        transfers[label] += size
        copies.append([gpu, label, src, count, size, ns / 1e6])
    callbacks = list(db.execute("""
        SELECT start,end,text FROM NVTX_EVENTS
        WHERE text GLOB 'ifn_stage_*' AND start>=? AND end<=? ORDER BY start""", interval))
    detail = {}
    if callbacks:
        rows = device_spans(db, interval)
        stages = stage_activity(callbacks, rows, *interval)
        if abs(sum(s["idle_s"] for s in stages.values()) - activity["neither"]) > 1e-6:
            raise ValueError("Callback idle times do not reconcile")
        detail["callbacks"] = stages
        by_stage = stage_transfers(callbacks, db.execute("""
            SELECT start,end,copyKind,srcKind,dstKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE start>=? AND end<=? ORDER BY start""", interval), *interval)
        if sum(by_stage.values(), Counter()) != transfers:
            raise ValueError("Callback bytes do not reconcile")
        detail["callback_bytes"] = by_stage
        spans = [(a, b) for a, b, label in callbacks if label == "ifn_stage_experts"]
        upload_spans = spans
        if spans and prefetch:
            # Prefetch starts in attention and can cross into the expert
            # callback. The previous callback has joined all its workers.
            upload_spans = list(zip([interval[0]] + [b for _, b in spans[:-1]],
                                    [b for _, b in spans], strict=True))
        if striped and spans:
            detail["striped"] = striped_summary(spans, db.execute("""
                SELECT start,end,NULL,NULL,NULL,0 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
                UNION ALL
                SELECT start,end,copyKind,srcKind,dstKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=? ORDER BY 1""", interval * 2), local_sum, prefetch)
        if spans:
            detail["expert_uploads"], detail["upload_overlap"] = expert_trace(db, interval, upload_spans)
    return dict(duration_s=duration, activity_s=activity, devices=devices, transfers=dict(transfers), **detail,
                copies=copies, kernels=kernels, expert_grids=expert_grids, runtime=api, idle_s=gaps)


def pair_attention_windows(windows, rows):
    """From layer lookup return to joint router entry, with one active device per layer."""
    rows = iter(rows)
    row = next(rows, None)
    busy, gaps = Counter(), Counter()
    end = elapsed = 0
    for a, b in windows:
        if not end <= a < b:
            raise ValueError("Invalid pair attention window")
        elapsed += b - a
        end = b
        events = []
        last = a
        while row and row[0] < b:
            x, y, name, device = row
            row = next(rows, None)
            if y <= a or x == y:
                continue
            if not a <= x < y <= b:
                raise ValueError("Activity crosses pair attention boundary")
            if device:
                if x < last:
                    raise ValueError("Overlapping paired attention device intervals")
                last = y
                busy[name] += y - x
                name = "device"
            events.extend(((x, 1, name), (y, -1, name)))
        gaps.update(idle_attribution(sorted(events), a, b))
    if not busy or abs((elapsed - sum(busy.values())) / 1e9 - sum(gaps.values())) > 1e-6:
        raise ValueError("Incomplete paired attention attribution")
    return dict(wall_s=elapsed / 1e9, active_s={k: v / 1e9 for k, v in busy.items()}, idle_s=gaps)


def joint_continuation(path, reference):
    """Inspect only the first warm pair after checking the whole replay."""
    trial = json.loads((path.with_suffix("") / "interleaved.json").read_text())
    control = json.loads((reference / "interleaved.json").read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    corpus = trial.get("prompt_turnover") and trial.get("decode_eviction") in (
        "stripe-prompt-count-slru90-v1", "stripe-prompt-count-slru90-match32-v1")
    if (trial != control or trial.get("tc_interleave") not in ("joint", "stripe")
            or len(runs) != (3 if corpus else 2) or len(original) < len(runs)):
        raise ValueError("Mismatched paired replay")
    for run, baseline in zip(runs, original):
        if (len(run["lanes"]) != 2 or len(baseline["lanes"]) != 2
                or run["swap_bytes"] != [0, 0, 0] or run["paired_steps"] <= 0
                or any(run.get(k) != baseline.get(k) for k in ("paired_steps", "decode_tiles", "remote_picks"))
                or any(len(row["tokens"]) != run["paired_steps"] + 1
                       or any(row[k] != ref[k] for k in ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))
                       for row, ref in zip(run["lanes"], baseline["lanes"]))):
            raise ValueError("Invalid paired replay")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        steps = list(db.execute("""
            SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_pair_step' ORDER BY start"""))
        if (len(steps) != runs[1]["paired_steps"] or any(a >= b for a, b in steps)
                or any(a[1] > b[0] for a, b in zip(steps, steps[1:]))):
            raise ValueError("Incomplete paired step trace")
        interval = (steps[0][0], steps[-1][1])
        result = analyze(db, interval)
        for label, table, condition in (
                ("kernels_only", "KERNEL", ""),
                ("uploads_only", "MEMCPY", "AND (copyKind=1 OR (copyKind=10 AND srcKind=1 AND dstKind=2))")):
            result[label] = utilization(db.execute(
                f"SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_{table} "
                f"WHERE start>=? AND end<=? {condition} ORDER BY start", interval), *interval)
        spans = list(db.execute("""
            SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_stage_joint'
            AND start>=? AND end<=? ORDER BY start""", interval))
        if (len(spans) != len(steps) * 48
                or any(not steps[i // 48][0] <= a < b <= steps[i // 48][1]
                       or (i and spans[i-1][1] > a) for i, (a, b) in enumerate(spans))):
            raise ValueError("Incomplete paired callback trace")
        if trial.get("tc_pair_attention") in ("private-query-v1", "private-query-v2") and trial["tc_interleave"] == "stripe":
            layers = db.execute("""
                SELECT end FROM NVTX_EVENTS WHERE text='ifn_stage_layer'
                AND start>=? AND end<=? ORDER BY start""", interval)
            windows = ((end, start) for (end,), (start, _) in zip(layers, spans, strict=True))
            activities = db.execute("""
                SELECT k.start,k.end,s.value,1 FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
                UNION ALL SELECT start,end,'dma',1 FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=?
                UNION ALL SELECT k.start,k.end,s.value,0 FROM CUPTI_ACTIVITY_KIND_RUNTIME k
                JOIN StringIds s ON s.id=k.nameId WHERE k.start>=? AND k.end<=? ORDER BY 1""", interval * 3)
            result["pair_attention_windows"] = pair_attention_windows(windows, activities)
        tiers = runs[1]["decode_expert_tiers"]
        staged = "decode_stage" in trial
        events = expert_events(db, interval, staged=staged)
        if staged:
            events = checked_stage_events(events, tiers, trial["decode_stage"]["chunk_mib"] << 20)
        events = list(events)
        result["pair_refills"] = pair_refill_timing(spans, events)
        if staged:
            projections = db.execute("""
                SELECT k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.demangledName
                WHERE k.start>=? AND k.end<=? AND (s.value LIKE '%ifn_small_exact_expert_linear<%'
                OR s.value LIKE '%ifn_shared_projection<%') ORDER BY k.start""", interval)
            result["pair_projection_s"] = pair_projection_timing(spans, events, projections)
            if not sum(result["pair_projection_s"].values()):
                raise ValueError("Missing pair projection activity")
        (uploads,), overlap = expert_overlap([interval], events)
        if ([t["gpu"] for t in tiers] != [0, 1]
                or any(d["pinned_bytes"] + d["pageable_bytes"] != t["expert_upload_bytes"]
                       for d, t in zip(overlap["devices"], tiers))):
            raise ValueError("Mismatched paired expert uploads")
        return dict(pair_steps=len(steps), pair_uploads=uploads, pair_overlap=overlap, **result)


def expert_starts(payload, chunk):
    """Validate ordered bank extents, preserving every intra-expert DMA gap."""
    layouts = expert_layouts()
    if chunk:
        if chunk != 1 << 20:
            raise ValueError("Unexpected Small staging chunk")
        # A pinned expert still uses four whole copies. A pageable expert
        # splits each bank independently, including its non-aligned tail.
        layouts += tuple(tuple(min(chunk, size - offset) for size in banks
                               for offset in range(0, size, chunk)) for banks in layouts)
    sizes = tuple(n for _, _, n in payload)
    starts = set()
    i = 0
    while i < len(sizes):
        starts.add(i)
        for layout in layouts:
            if sizes[i:i+len(layout)] == layout:
                i += len(layout)
                break
        else:
            raise ValueError("Unexpected Small expert copy layout")
    return starts


def split_delay(spans, projections, uploads, *, chunk=None):
    """Signed delay from the resident down projection to the first expert copy on one card."""
    kernels, copies = iter(projections), iter(uploads)
    kernel, copy = next(kernels, None), next(copies, None)
    delay = []
    before = between = within = after = busy = 0
    misses = fallback = 0
    resident = cold = incremental = pipeline = multi = 0
    previous = 0
    for a, b in spans:
        if not previous <= a < b:
            raise ValueError("Overlapping decode callbacks")
        previous = b
        ops = []
        while kernel and kernel[0] < b:
            if not a <= kernel[0] < kernel[1] <= b:
                raise ValueError("Projection outside decode callback")
            ops.append(kernel)
            kernel = next(kernels, None)
        payload = []
        while copy and copy[0] < b:
            if not a <= copy[0] < copy[1] <= b:
                raise ValueError("Upload outside decode callback")
            payload.append(copy)
            copy = next(copies, None)
        starts = expert_starts(payload, chunk)
        misses += len(starts)
        # One gate/up and down for a uniform route, two pairs for a split.
        if len(ops) == 4 and payload:
            left, right = ops[1][1], ops[2][0]
            if left > right or any(end > right for _, end, _ in payload):
                raise ValueError("Refill after dependent projection")
            delay.append(payload[0][0] - left)
            # Partition the gap between the two projection pairs on this card.
            # Ignore DMA hidden before resident completion. Union overlapping copies.
            cursor = left
            for i, (start, end, _) in enumerate(payload):
                if i == 0:
                    before += max(0, start - cursor)
                elif i not in starts:
                    within += max(0, start - cursor)
                else:
                    between += max(0, start - cursor)
                busy += max(0, end - max(start, cursor))
                cursor = max(cursor, end)
            after += right - cursor
            # Optimistic same-callback overlap. Count only projection kernel
            # time. Resident work may move anywhere across the DMA union.
            # Cold work must wait for one expert to arrive. Even then grant
            # the entire cold wave, including the last expert, as movable.
            if any(x[1] > y[0] for x, y in zip(ops, ops[1:])):
                raise ValueError("Overlapping dependent projections")
            hot_ns, cold_ns = (sum(end - start for start, end in pair)
                               for pair in (ops[:2], ops[2:]))
            first_ready = max(end for _, end, _ in payload[:min(starts - {0}, default=len(payload))])
            dma = late = hidden = 0
            cursor = a
            for start, end, _ in payload:
                start = max(start, cursor)
                if start < end:
                    dma += end - start
                    late += max(0, end - max(start, first_ready))
                    hidden += sum(max(0, min(end, v) - max(start, u)) for u, v in ops[:2])
                    cursor = end
            multi += len(starts) > 1
            resident += hot_ns
            cold += cold_ns
            incremental += min(dma, hot_ns) - hidden
            pipeline += min(dma, hot_ns + min(late, cold_ns)) - hidden
        elif len(ops) == 2 * TOP_K and payload:
            fallback += 1  # Scalar access for every expert.
        elif len(ops) != 2 or payload:
            raise ValueError("Incomplete expert projections or missing split refill")
    if kernel or copy:
        raise ValueError("Unassigned expert activity")
    return dict(misses=misses, mixed=len(delay), fallback=fallback, early=sum(d < 0 for d in delay),
                projection_overlap=dict(multi=multi, resident_ns=resident, cold_ns=cold,
                                        resident_extra_ns=incremental, combined_extra_ns=pipeline),
                median_gap_us=median(delay) / 1000 if delay else None,
                refill_s=dict(before=before / 1e9, within=within / 1e9, between=between / 1e9,
                              after=after / 1e9, busy=busy / 1e9))


def stage_continuation(path, reference):
    """Use device unions for concurrent callbacks on the first warm TC pair."""
    trial = json.loads((path.with_suffix("") / "interleaved.json").read_text())
    control = json.loads((reference / "interleaved.json").read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    if (trial != control or trial.get("tc_interleave") != "scalar"
            or len(runs) != 3 or len(original) != len(runs) or trial["generate"] < 2):
        raise ValueError("Mismatched stage replay")
    steps = trial["generate"] - 1
    tag = original[1].get("stage_trial")
    for run, baseline in zip(runs, original):
        if (len(run["lanes"]) != 2 or len(baseline["lanes"]) != 2
                or run["swap_bytes"] != [0, 0, 0] or run["paired_steps"] != 0
                or tag not in (None, "two-stage-handoff-v1")
                or run.get("stage_trial") != tag or baseline.get("stage_trial") != tag
                or any(len(row["tokens"]) != steps + 1
                       or any(row[k] != ref[k] for k in ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))
                       for row, ref in zip(run["lanes"], baseline["lanes"]))):
            raise ValueError("Invalid stage replay")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # The NVTX range that triggered capture can be absent. Scalar
        # ownership spans are nested across lanes, so use only their edges.
        ranges = list(db.execute("""
            SELECT start,end,globalTid,text FROM NVTX_EVENTS
            WHERE text IN ('ifn_stage_layer','ifn_stage_head','ifn_stage_handoff',
                           'ifn_stage_device_attention','ifn_stage_decode_post') ORDER BY start"""))
        expected = ["ifn_stage_layer", "ifn_stage_device_attention", "ifn_stage_decode_post"] * 24
        expected = expected + ["ifn_stage_handoff"] + expected + ["ifn_stage_head"]
        threads = {t for _, _, t, _ in ranges}
        if len(threads) != (2 if tag else 1):
            raise ValueError("Wrong number of stage owners")
        spans = [[], []]
        for thread in threads:
            events = [(a, b, label) for a, b, t, label in ranges if t == thread]
            if ([label for _, _, label in events] != expected * (steps if tag else 2 * steps)
                    or any(a >= b or (i and events[i-1][1] > a) for i, (a, b, _) in enumerate(events))):
                raise ValueError("Incomplete stage callbacks")
            for i, (a, b, label) in enumerate(events):
                if label == "ifn_stage_decode_post":
                    # A full miss continues through ifn_stage_routed before
                    # the next layer, handoff or head on the same thread.
                    spans[int(i % len(expected) > 3 * 24)].append((a, events[i + 1][0]))
        interval = ranges[0][0], max(b for _, b, _, _ in ranges)
        activity = activity_seconds(db, interval)
        kernels = utilization(db.execute("""
            SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE start>=? AND end<=? ORDER BY start""", interval), *interval)
        tiers = runs[1]["decode_expert_tiers"]
        staged = "decode_stage" in trial
        chunk = trial["decode_stage"]["chunk_mib"] << 20 if staged else None
        events = expert_events(db, interval, staged)
        if staged:
            events = checked_stage_events(events, tiers, chunk)
        (uploads,), overlap = expert_overlap([interval], events)
        if ([t["gpu"] for t in tiers] != [0, 1] or min(kernels["active_s"]) <= 0
                or any(d["pinned_bytes"] + d["pageable_bytes"] != t["expert_upload_bytes"]
                       for d, t in zip(overlap["devices"], tiers))):
            raise ValueError("Mismatched stage activity or expert uploads")
        copies = [[], []]
        for a, b, gpu, pinned, size in expert_events(db, interval, staged):
            if pinned is not None:
                copies[gpu].append((a, b, size))
        delays = []
        for gpu in (0, 1):
            kernels_by_time = db.execute("""
                SELECT k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.shortName
                WHERE s.value='ifn_small_exact_expert_linear' AND k.deviceId=?
                AND k.start>=? AND k.end<=? ORDER BY k.start""", (gpu, *interval))
            timing = split_delay(sorted(spans[gpu]), kernels_by_time, copies[gpu], chunk=chunk)
            if (timing["mixed"] + timing["fallback"] != tiers[gpu]["route_misses"]
                    or timing["misses"] != tiers[gpu]["misses"]):
                raise ValueError("Mismatched route or expert miss count")
            delays.append(timing)
        return dict(steps_per_lane=steps, split_delays=delays, duration_s=(interval[1] - interval[0]) / 1e9,
                    activity_s=activity, devices=device_activity(db, interval), kernels=kernels,
                    uploads=uploads, overlap=overlap)


def scalar_post_spans(callbacks):
    """Include the scalar fallback when all eight slots are absent."""
    spans = []
    routed = 0
    open_post = False
    last = 0
    for start, end, label in callbacks:
        if not last <= start < end:
            raise ValueError("Invalid scalar callbacks")
        last = end
        if label == "ifn_stage_routed" and open_post and routed < TOP_K:
            routed += 1
        elif label == "ifn_stage_device_convolution" and routed == TOP_K:
            spans[-1] = spans[-1][0], end
            routed = 0
            open_post = False
        elif routed or label in ("ifn_stage_device_convolution", "ifn_stage_routed"):
            raise ValueError("Invalid scalar fallback")
        else:
            open_post = label == "ifn_stage_decode_post"
            if open_post:
                spans.append((start, end))
    if routed:
        raise ValueError("Incomplete scalar fallback")
    return spans


def scalar_dense_traffic(grids, steps):
    """Logical BF16 weight traffic for Small's four-rows-per-block GEMV."""
    if steps <= 0:
        raise ValueError("Missing Small scalar decode transitions")
    # Per transition. Each sixth layer projects two dynamic tap vectors.
    shapes = (("query_gate", 6144, HIDDEN, 2 * LAYERS), ("output", HIDDEN, 6144, LAYERS),
              ("head", VOCAB, HIDDEN, 1), ("kv", 1024, HIDDEN, 2 * LAYERS),
              ("relative", 768, HIDDEN, LAYERS), ("router", EXPERTS, HIDDEN, LAYERS),
              ("sink", 48, HIDDEN, LAYERS), ("taps", 32, HIDDEN, 2 * (LAYERS // 6)))
    expected = {(n + 3) // 4: (name, n * k * 2, count) for name, n, k, count in shapes}
    result = {}
    for grid, height, block, calls, ns in grids:
        if height != 1 or block != 128 or grid not in expected:
            raise ValueError("Unexpected Small scalar BF16 grid")
        name, size, count = expected.pop(grid)
        if calls != steps * count or ns <= 0:
            raise ValueError("Incomplete Small scalar BF16 launches")
        result[name] = dict(calls_per_step=count, weight_bytes_per_step=size * count,
                            ms_per_step=ns / steps / 1e6, effective_gb_s=size * calls / ns)
    if expected:
        raise ValueError("Missing Small scalar BF16 projection")
    return result


def scalar_split_timing(spans, events, products, layers):
    """Signed delay from the resident down projection to first expert DMA."""
    buckets = {"nvfp4": [], "mxfp8": []}
    windows = Counter()
    counts = [0] * LAYERS
    transfers = iter((a, b) for a, b, _, src, _ in events if src is not None)
    products = iter(products)
    dma, product = next(transfers, None), next(products, None)
    for i, (start, end) in enumerate(spans):
        first = None
        while dma and dma[0] < end:
            if not start <= dma[0] < dma[1] <= end:
                raise ValueError("Expert DMA outside scalar post")
            if first is None:
                first = dma[0]
            dma = next(transfers, None)
        grids = []
        while product and product[0] < end:
            if not start <= product[0] < product[1] <= end:
                raise ValueError("Expert product outside scalar post")
            grids.append(product)
            product = next(products, None)
        # One gate/up and one down per half. Fully cold routes have
        # no resident half and cannot overlap a refill this way.
        if first is not None and len(grids) == 4:
            counts[i % LAYERS] += 1
            name = "nvfp4" if i % LAYERS < 40 else "mxfp8"
            buckets[name].append(first - grids[1][1])
            windows[name] += grids[1][1] - grids[0][0]
    expected = [sum(row["miss_histogram"][1:-1]) for row in layers]
    if dma or product or counts != expected:
        raise ValueError("Incomplete scalar split trace")
    return {name: dict(routes=len(gaps), dma_before_finish=sum(x < 0 for x in gaps),
                       resident_window_s=windows[name] / 1e9,
                       median_gap_us=median(gaps) / 1000, late_s=sum(max(x, 0) for x in gaps) / 1e9)
            for name, gaps in buckets.items() if gaps}


def scalar_refills(steps, spans, activities, tiers, cut):
    """Match synchronous post callbacks to layers and quantify refill exposure."""
    if not 0 < cut < LAYERS or len(spans) != LAYERS * len(steps) or not steps:
        raise ValueError("Incomplete scalar layer trace")
    for step, (start, end) in enumerate(steps):
        if not start <= spans[step * LAYERS][0] < spans[(step + 1) * LAYERS - 1][1] <= end:
            raise ValueError("Layer outside scalar step")

    def on_owner():
        index = 0
        for a, b, gpu, source, size in activities:
            if source is not None:
                while index < len(spans) and a >= spans[index][1]:
                    index += 1
                if (index == len(spans) or not spans[index][0] <= a < b <= spans[index][1]
                        or gpu != int(index % LAYERS >= cut)):
                    raise ValueError("Expert upload outside owning layer")
            yield a, b, source, size

    rows = expert_uploads(spans, on_owner())
    layers = []
    layouts = expert_layouts()
    for layer in range(LAYERS):
        visits = rows[layer::LAYERS]
        unit = sum(layouts[int(layer >= 40)])
        hits, refills = [], []
        histogram = [0] * (TOP_K + 1)
        misses = 0
        for (a, b), row in zip(spans[layer::LAYERS], visits, strict=True):
            count, remainder = divmod(row["pinned_bytes"] + row["pageable_bytes"], unit)
            if remainder or count > TOP_K:
                raise ValueError("Incomplete scalar expert payload")
            misses += count
            histogram[count] += 1
            (refills if count else hits).append(b - a)
        # Counterfactual includes the scheduling cost of a miss. Keep signed
        # differences and leave layers without a hit control unidentified.
        excess = (sum(refills) - len(refills) * median(hits)) / 1e9 if hits else None
        layers.append(dict(layer=layer, miss_histogram=histogram,
                           hit_calls=len(hits), refill_calls=len(refills),
                           misses=misses, upload_bytes=unit * misses, hit_s=sum(hits) / 1e9,
                           refill_s=sum(refills) / 1e9, excess_s=excess,
                           exposed_s=sum(r["exposed_s"] for r in visits),
                           overlap_s=sum(r["overlap_s"] for r in visits)))
    for group, tier in zip((layers[:cut], layers[cut:]), tiers, strict=True):
        if (sum(r["upload_bytes"] for r in group) != tier["expert_upload_bytes"]
                or sum(r["misses"] for r in group) != tier["misses"]
                or sum(r["refill_calls"] for r in group) != tier["route_misses"]):
            raise ValueError("Scalar layer refills disagree with cache counters")
    return layers


def refill_bounds(layers, steps):
    """Fixed routing and no lookahead. Service times exclude all compute."""
    # core-1 measurements for one and two pinned links in GiB/s.
    single, dual = 53.6, 107.1
    if steps < 1 or not layers:
        raise ValueError("Missing scalar samples")
    totals = Counter()
    histogram = Counter()
    for row in layers:
        counts = row["miss_histogram"]
        if len(counts) != TOP_K + 1 or sum(counts) != steps or any(n < 0 for n in counts):
            raise ValueError("Invalid layer miss histogram")
        unit = sum(expert_layouts()[int(row["layer"] >= 40)])
        for k, n in enumerate(counts):
            histogram[k] += n
            totals["single"] += k * n * unit
            totals["balanced_whole"] += ((k + 1) // 2) * n * unit
    if sum(layer["upload_bytes"] for layer in layers) != totals["single"]:
        raise ValueError("Miss histogram and payload disagree")
    return dict(miss_histogram=[histogram[i] for i in range(TOP_K + 1)],
                pinned_ms_per_step=dict(single=totals["single"] * 1000 / (steps * 2**30 * single),
                                        balanced_whole=totals["balanced_whole"] * 1000 / (steps * 2**30 * single),
                                        split=totals["single"] * 1000 / (steps * 2**30 * dual)))


def callback_gaps(spans, activities):
    """Split synchronous callback idle time at first and last device activity."""
    events = iter(activities)
    event = next(events, None)
    previous = cursor = 0
    totals = {}
    for start, end, label in spans:
        if not cursor <= start < end:
            raise ValueError("Invalid callback order")
        cursor = end
        covered = start
        row = totals.setdefault(label, Counter())
        while event is not None and event[0] < end:
            a, b = event
            if a < previous or a >= b or b > end or a < start < b:
                raise ValueError("Invalid activity or crossing callback boundary")
            previous = a
            if a >= start:
                row["entry" if covered == start else "inside"] += max(0, a - covered)
                covered = max(covered, b)
            event = next(events, None)
        if covered == start:
            raise ValueError("Missing callback activity")
        row["exit"] += end - covered
    return {label: {k: v / 1e9 for k, v in row.items()} for label, row in totals.items()}


def stripe_start_skew(windows, copies):
    """Align the first DMA of each stripe, keeping each device's own gaps fixed."""
    events = iter(copies)
    event = next(events, None)
    delays = []
    single = dual_ns = saved_ns = 0
    cursor = 0
    for start, end, kind in windows:
        if kind != "refill":
            continue
        if not cursor <= start < end:
            raise ValueError("Invalid refill envelope")
        first, last = [end, end], [start, start]
        cursor = start
        while event is not None and event[0] < end:
            a, b, gpu = event
            if gpu not in (0, 1) or not cursor <= a < b <= end:
                raise ValueError("Invalid stripe DMA")
            first[gpu] = min(first[gpu], a)
            last[gpu] = max(last[gpu], b)
            cursor = a
            event = next(events, None)
        if min(first) != start or max(last) != end:
            raise ValueError("Missing stripe DMA boundary")
        cursor = end
        if end in first:
            single += 1
            continue
        delays.append(first[1] - first[0])
        dual_ns += end - start
        saved_ns += end - start - max(last[i] - first[i] for i in (0, 1))
    if event is not None:
        raise ValueError("Unassigned stripe DMA")
    return dict(single=single, dual=len(delays), gpu1_first=sum(t < 0 for t in delays),
                median_gpu1_delay_us=median(delays) / 1000 if delays else None,
                dual_s=dual_ns / 1e9, aligned_savings_s=saved_ns / 1e9)


def stripe_post_windows(spans, uploads):
    """Split each post callback around the union envelope of both GPUs' expert copies."""
    copies = iter(uploads)
    current = next(copies, None)
    for start, end in spans:
        if current is None or current[0] >= end:
            yield start, end, "no_upload"
            continue
        first = last = current[0]
        while current is not None and current[0] < end:
            a, b = current
            if not start <= first <= a < b <= end:
                raise ValueError("Expert upload outside post callback")
            last = max(last, b)
            current = next(copies, None)
        if start < first:
            yield start, first, "lead"
        yield first, last, "refill"
        if last < end:
            yield last, end, "drain"
    if current is not None:
        raise ValueError("Unmatched expert upload")


def stripe_cost_ranges(steps, posts, windows, markers):
    """Match optional diagnostic ranges to their containing step and post."""
    labels = ("dispatch", "cache", "join", "hash", "greedy")
    ranges = {name: [] for name in labels}
    for a, b, label in markers:
        if label not in ranges or a is None or b is None or a >= b:
            raise ValueError("Invalid stripe cost marker")
        ranges[label].append((a, b))
    if len(posts) != LAYERS * len(steps) or any(
            len(ranges[k]) != (len(posts) if k in labels[:3] else len(steps)) for k in labels):
        raise ValueError("Incomplete stripe cost markers")
    resident = {a for a, _, kind in windows if kind == "no_upload"}
    for index, (start, end) in enumerate(steps):
        cursor = start
        for j in range(index * LAYERS, (index + 1) * LAYERS):
            a, b = posts[j]
            if not cursor <= a < b <= end:
                raise ValueError("Misplaced stripe post")
            cursor = a
            for name in labels[:3]:
                left, right = ranges[name][j]
                if not cursor <= left < right <= b:
                    raise ValueError("Misplaced stripe cost marker")
                yield left, right, ("resident_" if a in resident else "upload_") + name
                cursor = right
            cursor = b
        for name in labels[3:]:
            left, right = ranges[name][index]
            if not cursor <= left < right <= end:
                raise ValueError("Misplaced scalar cost marker")
            yield left, right, name
            cursor = right


def resident_balance(samples):
    """Model aligned gate/up through down spans, keeping refill callbacks out."""
    observed = aligned = equal = matched = covered = 0
    by_layer = {}
    for layer, picks, spans in samples:
        durations = [b - a for a, b in spans]
        elapsed = max(b for _, b in spans) - min(a for a, _ in spans)
        observed += elapsed
        aligned += max(durations)
        equal += sum(durations) / 2
        row = by_layer.setdefault(layer, Counter())
        row["calls"] += 1
        row["elapsed"] += elapsed
        if picks == TOP_K // 2:
            row["balanced"] += 1
            row["balanced_ns"] += elapsed
    # Compare against 4:4 cases in this layer only. Keep negative deltas.
    for row in by_layer.values():
        if row["balanced"]:
            covered += row["calls"]
            matched += row["elapsed"] - row["calls"] * row["balanced_ns"] / row["balanced"]
    return dict(observed_s=observed / 1e9, aligned_s=aligned / 1e9,
                equal_work_s=equal / 1e9, matched_calls=covered,
                matched_savings_s=matched / 1e9)


def resident_graph_shapes(steps, posts, windows, launches, cut, remote):
    """Count complete resident runs and exact scalar grid shapes on both GPUs."""
    resident = {(a, b) for a, b, kind in windows if kind == "no_upload"}
    if not 0 < cut < LAYERS or len(posts) != LAYERS * len(steps):
        raise ValueError("Invalid scalar layer layout")
    events = iter(launches)
    event = next(events, None)
    previous = [None] * LAYERS
    lengths, partitions = Counter(), {}
    samples = []
    complete = stable = prior = peer = 0
    for i, (start, end) in enumerate(steps):
        cursor = start
        streak = hits = 0
        for layer, (a, b) in enumerate(posts[i * LAYERS:(i + 1) * LAYERS]):
            if not cursor <= a < b <= end:
                raise ValueError("Post outside scalar step")
            cursor = b
            waves = [[], []]
            measure = (a, b) in resident
            bounds = {}
            while event and event[0] < b:
                x, y, gpu, gx, gy, gz = event
                # Two warps per CTA, one output channel per warp. Older
                # wide-prompt builds put the expert count on grid X.
                if (not a <= x < y <= b or gpu not in (0, 1) or gz != 1
                        or max(gx, gy) != HIDDEN // 2 or not 1 <= min(gx, gy) <= TOP_K):
                    raise ValueError("Invalid scalar expert grid")
                if measure:
                    first, previous_end = bounds.get(gpu, (x, x))
                    if x < previous_end:
                        raise ValueError("Overlapping scalar expert projections on one GPU")
                    bounds[gpu] = (first, y)
                waves[gpu].append(min(gx, gy))
                event = next(events, None)
            for wave in waves:
                if wave[::2] != wave[1::2]:
                    raise ValueError("Unpaired scalar projections")
            picks = [sum(w[::2]) for w in waves]
            if sum(picks) != TOP_K:
                raise ValueError("Incomplete scalar routing")
            peer += picks[int(layer < cut)]
            if layer == cut and streak:
                lengths[streak] += 1
                streak = 0
            if measure:
                if any(len(w) > 2 for w in waves):
                    raise ValueError("Multiple resident waves")
                hits += 1
                streak += 1
                samples.append((layer, picks[0], tuple(bounds.values())))
                partitions[a] = picks[0]
                prior += previous[layer] is not None
                stable += previous[layer] == picks[0]
                previous[layer] = picks[0]
            else:
                if streak:
                    lengths[streak] += 1
                    streak = 0
                previous[layer] = None
        if streak:
            lengths[streak] += 1
        complete += hits == LAYERS
    if event or peer != remote or len(partitions) != len(resident):
        raise ValueError("Unreconciled scalar graph trace")
    histogram = Counter(partitions.values())
    return partitions, dict(full_steps=complete, resident_runs=dict(sorted(lengths.items())),
                            resident_gpu0_picks=dict(sorted(histogram.items())),
                            adjacent_resident=prior, same_partition=stable,
                            balance=resident_balance(samples))


def resident_stripe_phases(windows, kernels):
    """Split no-upload callbacks at observed router, projection and reduction boundaries."""
    events = iter(kernels)
    event = next(events, None)
    for start, end, kind in windows:
        if kind != "no_upload":
            continue
        while event and event[0] < start:
            event = next(events, None)
        selected, products, reduced = [], [], []
        while event and event[0] < end:
            a, b, name = event
            if not start <= a < b <= end:
                raise ValueError("Incomplete resident kernel")
            if name == "ifn_small_select_resident":
                selected.append(b)
            elif name == "ifn_small_exact_expert_linear":
                products.append((a, b))
            elif name == "ifn_small_accumulate_selected":
                reduced.append(a)
            event = next(events, None)
        if len(selected) != 1 or len(reduced) != 1 or not products:
            raise ValueError("Missing or repeated resident phase")
        first, last = products[0][0], max(b for _, b in products)
        if not selected[0] <= first < last <= reduced[0]:
            raise ValueError("Out-of-order resident projection")
        yield start, selected[0], "route"
        if selected[0] < first:
            yield selected[0], first, "submit"
        yield first, last, "project"
        if last < reduced[0]:
            yield last, reduced[0], "return"
        yield reduced[0], end, "finish"


def scalar_stripe_handoff(rows, steps, remote):
    """Check core-1's unmapped CUDA peer copies, reported as two staged legs."""
    # Send the input and route per layer. Return original indices and individual
    # FP32 rows, plus the single five-row frame crossing at the 24/24 split.
    width = HIDDEN * 4
    expected = steps * (LAYERS * (width + (2 * TOP_K + 1) * 4) + 5 * width)
    expected += remote * (width + 4)
    if dict(rows) != {1: expected, 2: expected}:
        raise ValueError("Mismatched staged solo peer traffic")
    return expected


def check_continuation_panel(trial, control, captures, references, warm, refills):
    """Match both warm-up and measured histories, including fresh-prompt rotation."""
    stripe = trial.get("continuation") == "scalar-stripe-v1"
    if stripe and (not warm or refills):
        raise ValueError("Use --warm-continuation for striped solo decode")
    if warm and trial.get("prompt_turnover"):
        prompts = control["prompts"]
        if (not stripe or len(prompts) != references or len(prompts) != 7
                or len(set(map(tuple, prompts))) != 7 or trial["prompts"] != prompts[:2]):
            raise ValueError("Mismatched fresh decode prefix")
        control = dict(control, prompts=prompts[:2])
    if (trial != control or (not stripe and trial.get("continuation") != "scalar-layer-owner-v1")
            or captures != (2 if warm else 1) or references < captures
            or warm and len(trial["prompts"]) != (2 if trial.get("prompt_turnover") else 1)):
        raise ValueError("Mismatched continuation profile")
    return stripe


def tail_labels(steps):
    slow = set(sorted(steps, key=lambda span: span[1] - span[0], reverse=True)[:(len(steps) + 19) // 20])
    return [(a, b, "slowest_5pct" if (a, b) in slow else "rest") for a, b in steps]


def stripe_link_bounds(steps, posts, dma, expected_bytes, *, service=None, schedule=None):
    """Price the observed stripe and two ideal placements on the same layer misses."""
    if not steps or len(posts) != len(steps) * LAYERS:
        raise ValueError("Incomplete stripe layer visits")
    sizes = [sum(parts) for parts in expert_layouts()]
    copies = iter(dma)
    event = next(copies, None)
    cursor = 0
    totals = {}
    for i, (start, end, label) in enumerate(tail_labels(steps)):
        counts = totals.setdefault(label, Counter())
        counts["steps"] += 1
        for layer, (a, b) in enumerate(posts[i * LAYERS:(i + 1) * LAYERS]):
            if not max(start, cursor) <= a < b <= end:
                raise ValueError("Misplaced stripe post")
            cursor = b
            pair = [0, 0]
            first, last, busy = [b, b], [a, a], [0, 0]
            overlap, previous = 0, a
            while event and event[0] < b:
                left, right, gpu, size = event
                if gpu not in (0, 1) or not a <= left < right <= b or size <= 0:
                    raise ValueError("Misplaced stripe payload")
                if left < last[gpu]:
                    raise ValueError("Overlapping stripe uploads on one device")
                if left < previous:
                    raise ValueError("Unordered stripe uploads")
                previous = left
                overlap += max(0, min(right, last[1 - gpu]) - left)
                first[gpu] = min(first[gpu], left)
                last[gpu] = right
                busy[gpu] += right - left
                pair[gpu] += size
                event = next(copies, None)
            unit = sizes[int(layer >= 40)]
            if any(n % unit for n in pair) or sum(pair) > TOP_K * unit:
                raise ValueError("Invalid whole expert payload")
            misses = sum(pair) // unit
            counts["payload"] += sum(pair)
            counts["fixed"] += max(pair)
            counts["balanced_whole"] += ((misses + 1) // 2) * unit
            counts["single_misses"] += misses == 1
            counts["refills"] += misses > 0
            if schedule is not None and misses:
                schedule.append((i, layer, pair[0] // unit, pair[1] // unit))
            if service is not None and misses:
                # The last device to finish determines the DMA envelope.
                # Other device work can overlap every part of this interval.
                d = int(last[1] > last[0])
                mode = "dual" if all(pair) else "single"
                row = service.setdefault(label, {}).setdefault(mode, Counter())
                row["visits"] += 1
                row["bytes"] += sum(pair)
                row["last_device_bytes"] += pair[d]
                row["both_busy_ns"] += overlap
                row["busy_ns"] += busy[d]
                row["start_delay_ns"] += first[d] - min(first)
                row["gaps_ns"] += last[d] - first[d] - busy[d]
                row["envelope_ns"] += last[d] - min(first)
    if event or sum(row["payload"] for row in totals.values()) != expected_bytes:
        raise ValueError("Unreconciled stripe payload")
    return totals


def warm_step_tail(steps, events, activity, expected_bytes):
    """Split synchronous steps by duration, counting expert DMA outside kernel time."""
    if not steps:
        raise ValueError("Missing decode steps")
    spans = tail_labels(steps)
    start, end = steps[0][0], steps[-1][1]
    result = stage_activity(spans, activity, start, end)
    if any(row["idle_s"] != row["wall_s"] for row in result.values() if not row["calls"]):
        raise ValueError("Device activity outside decode steps")
    result = {k: row for k, row in result.items() if row["calls"]}
    uploads = expert_uploads(steps, ((a, b, kind, n) for a, b, _, kind, n in events))
    for (_, _, label), upload in zip(spans, uploads, strict=True):
        row = result[label]
        row["expert_bytes"] = row.get("expert_bytes", 0) + upload["pinned_bytes"] + upload["pageable_bytes"]
        row["exposed_expert_s"] = row.get("exposed_expert_s", 0) + upload["exposed_s"]
    if sum(row["expert_bytes"] for row in result.values()) != expected_bytes:
        raise ValueError("Unreconciled step uploads")
    return result


def continuation(path, reference, *, warm=False, refills=False):
    """Check all generations up to the captured scalar decode."""
    trial = json.loads((path.with_suffix("") / "generation.json").read_text())
    control = json.loads((reference / "generation.json").read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    stripe = check_continuation_panel(trial, control, len(runs), len(original), warm, refills)
    for run, baseline in zip(runs, original):
        if (len(run["tokens"]) < 2 or len(run["decode_seconds"]) != len(run["tokens"]) - 1
                or run.get("continuation_trace") or run["decode_swap_bytes"] != [0, 0]
                or run["prompt_swap_bytes"] != [0, 0]
                or run.get("stripe_trial") != baseline.get("stripe_trial")
                or any(run[k] != baseline[k] for k in ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))):
            raise ValueError("Invalid continuation replay")
        if stripe:
            for sample in (run, baseline):
                check_solo_stripe(trial, sample, len(sample["decode_seconds"]))
            if run["solo_remote"] != baseline["solo_remote"]:
                raise ValueError("Striped route count changed")
    run = runs[-1]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        steps = list(db.execute("""
            SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_scalar_step' ORDER BY start"""))
        if (len(steps) != len(run["decode_seconds"]) or any(a >= b for a, b in steps)
                or any(a[1] > b[0] for a, b in zip(steps, steps[1:]))):
            raise ValueError("Incomplete scalar step trace")
        if warm:
            ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_warm_decode'"))
            if (len(ranges) != 1 or None in ranges[0] or not ranges[0][0] <= steps[0][0] < steps[-1][1] <= ranges[0][1]):
                raise ValueError("Incomplete warm decode range")
            interval = steps[0][0], steps[-1][1]
            tiers = run["decode_expert_tiers"]
            staged = "decode_stage" in trial
            events = expert_events(db, interval, staged)
            if staged:
                events = checked_stage_events(events, tiers, trial["decode_stage"]["chunk_mib"] << 20)
            (uploads,), overlap = expert_overlap([interval], events)
            if ([t["gpu"] for t in tiers] != [0, 1] or any(
                    d["pinned_bytes"] + d["pageable_bytes"] != t["expert_upload_bytes"]
                    for d, t in zip(overlap["devices"], tiers, strict=True))):
                raise ValueError("Mismatched warm expert uploads")
            reference_tiers = original[1]["decode_expert_tiers"]
            if [t["gpu"] for t in reference_tiers] != [0, 1]:
                raise ValueError("Invalid reference device order")
            delta = [t["expert_upload_bytes"] - r["expert_upload_bytes"]
                     for t, r in zip(tiers, reference_tiers, strict=True)]
            detail = {}
            if stripe:
                legs = db.execute("""
                    SELECT copyKind,sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start>=? AND end<=? AND srcKind=2 AND dstKind=2 AND copyKind IN (1,2)
                    GROUP BY copyKind""", interval)
                detail["peer_payload_bytes"] = scalar_stripe_handoff(legs, len(steps), run["solo_remote"])
                detail["compute_overlap_s"] = utilization(db.execute("""
                    SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL
                    WHERE start>=? AND end<=? ORDER BY start""", interval), *interval)["simultaneous_s"]
                posts = list(db.execute("""
                    SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_stage_decode_post'
                    AND start>=? AND end<=? ORDER BY start""", interval))
                if len(posts) != LAYERS * len(steps):
                    raise ValueError("Incomplete stripe post callbacks")
                payloads = [(a, b, gpu, size) for a, b, gpu, kind, size in expert_events(db, interval, staged)
                            if kind is not None]
                detail["stripe_service"] = {}
                detail["stripe_link_bytes"] = stripe_link_bounds(
                    steps, posts, payloads, uploads["pinned_bytes"] + uploads["pageable_bytes"],
                    service=detail["stripe_service"])
                dma = [(a, b, gpu) for a, b, gpu, _ in payloads]
                rows = device_spans(db, interval)
                spans = list(stripe_post_windows(posts, ((a, b) for a, b, _ in dma)))
                markers = list(db.execute("""
                    SELECT start,end,substr(text,10) FROM NVTX_EVENTS
                    WHERE text GLOB 'ifn_cost_*' ORDER BY start"""))
                if markers:
                    costs = stripe_cost_ranges(steps, posts, spans, markers)
                    detail["stripe_costs"] = stage_activity(costs, device_spans(db, interval), *interval)
                detail["stripe_skew"] = stripe_start_skew(spans, dma)
                detail["step_tail"] = warm_step_tail(
                    steps, expert_events(db, interval, staged), device_spans(db, interval),
                    uploads["pinned_bytes"] + uploads["pageable_bytes"])
                grids = db.execute("""
                    SELECT k.start,k.end,k.deviceId,k.gridX,k.gridY,k.gridZ
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                    WHERE s.value='ifn_small_exact_expert_linear'
                    AND k.start>=? AND k.end<=? ORDER BY k.start""", interval)
                partitions, detail["graph_shapes"] = resident_graph_shapes(
                    steps, posts, spans, grids, trial["layer_cut"], run["solo_remote"])
                windows = stage_activity(spans, rows, *interval)
                attention = list(db.execute("""
                    SELECT start,end,'attention' FROM NVTX_EVENTS WHERE text='ifn_stage_device_attention'
                    AND start>=? AND end<=? ORDER BY start""", interval))
                if len(attention) != len(posts):
                    raise ValueError("Incomplete scalar attention callbacks")
                resident = [span for span in spans if span[2] == "no_upload"]
                gaps = callback_gaps(sorted(attention + resident), device_spans(db, interval))
                detail["callback_gaps_s"] = gaps
                if "no_upload" in windows:
                    kernels = db.execute("""
                        SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON s.id=k.shortName
                        WHERE k.start>=? AND k.end<=? ORDER BY k.start""", interval)
                    ranges = list(resident_stripe_phases(spans, kernels))
                    split = stage_activity(ranges, device_spans(db, interval), *interval)
                    # Only count gaps after selection and before the ordered
                    # reduction. Keep routing, expert work and callback exit.
                    groups = []
                    for a, b, label in ranges:
                        if label == "route":
                            shape = str(partitions[a])
                        elif label in ("submit", "return"):
                            groups.append((a, b, shape))
                    totals = stage_activity(groups, device_spans(db, interval), *interval)
                    idle = {k: v["idle_s"] for k, v in totals.items() if k.isdigit()}
                    expected = sum(split[k]["idle_s"] for k in ("submit", "return") if k in split)
                    if abs(sum(idle.values()) - expected) > 1e-9:
                        raise ValueError("Unreconciled dispatch gaps")
                    detail["graph_shapes"]["submit_return_idle_s"] = idle
                    phases = {k: split[k] for k in ("route", "submit", "project", "return", "finish")
                              if k in split}
                    for field in ("wall_s", "idle_s"):
                        if abs(sum(v[field] for v in phases.values()) - windows["no_upload"][field]) > 1e-9:
                            raise ValueError("Resident stripe times do not reconcile")
                    detail["resident_phases"] = phases
                detail["post_windows"] = {k: windows[k] for k in ("lead", "refill", "drain", "no_upload")
                                          if k in windows}
            if refills:
                spans = scalar_post_spans(db.execute("""
                    SELECT start,end,text FROM NVTX_EVENTS
                    WHERE text GLOB 'ifn_stage_*' AND start>=? AND end<=? ORDER BY start""", interval))
                events = expert_events(db, interval, staged)
                detail["layer_refills"] = scalar_refills(steps, spans, events, tiers, trial["layer_cut"])
                detail["core1_bound"] = refill_bounds(detail["layer_refills"], len(steps))
                if staged:
                    grids = db.execute("""
                        SELECT gridX,gridY,blockX,count(*),sum(end-start)
                        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                        WHERE s.value='ifn_cuda_linear_bf16_nosmem_t_kernel' AND start>=? AND end<=?
                        GROUP BY gridX,gridY,blockX""", interval)
                    detail["dense_traffic"] = scalar_dense_traffic(grids, len(steps))
                    products = db.execute("""
                        SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON s.id=k.shortName
                        WHERE s.value='ifn_small_exact_expert_linear' AND start>=? AND end<=?
                        ORDER BY start""", interval)
                    detail["split_timing"] = scalar_split_timing(
                        spans, expert_events(db, interval, staged), products, detail["layer_refills"])
            timeline = analyze(db, interval)
            if stripe:
                for label, row in gaps.items():
                    expected = (windows[label] if label == "no_upload"
                                else timeline["callbacks"]["ifn_stage_device_attention"])
                    if abs(sum(row.values()) - expected["idle_s"]) > 1e-9:
                        raise ValueError("Callback idle partition mismatch")
                idle = sum(window["idle_s"] for window in detail["post_windows"].values())
                if abs(idle - timeline["callbacks"]["ifn_stage_decode_post"]["idle_s"]) > 1e-9:
                    raise ValueError("Stripe post idle times do not reconcile")
            return dict(steps=len(steps), uploads=uploads, overlap=overlap, upload_delta_bytes=delta,
                        matched_upload_bytes=not any(delta), **detail, **timeline)
        result = []
        for start, end in ((0, 63), (63, 127), (127, len(steps))):
            if start < len(steps):
                last = min(len(steps), end)
                interval = (steps[start][0], steps[last-1][1])
                result.append(dict(first=start+1, last=last, **analyze(db, interval)))
        return result


def replay(path, reference, striped=False, *, solo_turnover=False):
    output = path.with_suffix("")
    name = "pipeline.json" if (output / "pipeline.json").exists() else "generation.json"
    raw = json.loads((output / name).read_text())
    original = json.loads((reference / name).read_text())
    runs = summarize(output / name, solo_turnover=solo_turnover)["runs"]
    if solo_turnover:
        summarize(reference / name, solo_turnover=True)
        if turnover_identity(raw) != turnover_identity(original):
            raise ValueError("Turnover configuration or predictions differ from baseline")
    else:
        if raw["prompts"] != original["prompts"] or len(original["runs"]) < len(runs):
            raise ValueError("Wrong baseline inputs or repetition count")
        for a, b in zip(raw["runs"], original["runs"]):
            if (a["tokens"], a["logits_sha256"]) != (b["tokens"], b["logits_sha256"]):
                raise ValueError("Replay drift")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = list(db.execute("""
            SELECT text,start,end FROM NVTX_EVENTS
            WHERE text IN ('ifn_checkpoint_index','ifn_device_setup','ifn_prompt','ifn_decode')
            ORDER BY start"""))
        if [r[0] for r in ranges] != ["ifn_checkpoint_index", "ifn_device_setup"] + ["ifn_prompt", "ifn_decode"] * len(runs):
            raise ValueError("Missing or incomplete NVTX ranges")
        local_sum = raw.get("expert_reduction") == "stripe-f32-v1"
        prefetch = raw.get("prompt_prefetch") in ("previous-window-ram-v1", "previous-window-yield-v1", "next-mx-yield-v1")
        phases = [dict(phase=name, **analyze(db, (a, b), striped and name == "ifn_prompt", local_sum, prefetch))
                  for name, a, b in ranges]
        if striped and any("striped" not in p for p in phases[2::2]):
            raise ValueError("Missing striped callbacks")
        if solo_turnover or raw.get("frame_mode") == "device_rows":
            for phase, run in zip(phases[2::2], raw["runs"], strict=True):
                uploads = phase.get("expert_uploads", [])
                measured = sum(u["pinned_bytes"] + u["pageable_bytes"] for u in uploads)
                expected = sum(t["expert_upload_bytes"] for t in run["prefill_expert_tiers"])
                if not uploads or measured != expected:
                    raise ValueError("Expert upload trace does not reconcile with cache counters")
        return phases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("reference", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stages", action="store_true", help="Analyze two long scalar histories")
    modes.add_argument("--paired", action="store_true", help="Analyze first warm independent paired decode")
    modes.add_argument("--continuation", action="store_true", help="Analyze a TC scalar continuation trace")
    modes.add_argument("--warm-continuation", action="store_true", help="Analyze a second scalar decode")
    modes.add_argument("--warm-refills", action="store_true", help="Attribute layer-owned warm scalar refills")
    modes.add_argument("--striped", action="store_true", help="Check peer copies against the declared expert reduction")
    args = parser.parse_args()
    if args.stages:
        print(json.dumps(stage_continuation(args.sqlite, args.reference), indent=2))
    elif args.paired:
        print(json.dumps(joint_continuation(args.sqlite, args.reference), indent=2))
    elif args.continuation or args.warm_continuation or args.warm_refills:
        print(json.dumps(continuation(args.sqlite, args.reference,
                                      warm=not args.continuation, refills=args.warm_refills), indent=2))
    else:
        print(json.dumps(replay(args.sqlite, args.reference, args.striped), indent=2))
