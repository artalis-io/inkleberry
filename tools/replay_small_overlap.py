#!/usr/bin/env python3
"""Replay Small's two device owners with bounded independent continuations."""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from analyze_small_campaign import checked_stage_events, expert_events, expert_uploads
from analyze_small_pair_idle import joint_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_tc_pair import stage_ownership


def panel(path, release="early"):
    data = json.loads(path.read_text())
    run = data["runs"][1]
    if (data["tc_interleave"] != "stage-pairs" or run["release_policy"] != release
            or data["generate"] != 128 or any(run["swap_bytes"])):
        raise ValueError("Unexpected release policy or invalid eight-request capture")
    stage_ownership(run, 8, rows=2)
    for part in range(3):
        order = sorted((a, i) for i, spans in enumerate(run["stage_spans"]) for _, a, _ in spans[part::3])
        if [i for _, i in order] != list(range(4)) * 127:
            raise ValueError("Unmatched dispatch order")
    return data, run


def layers(path, data, run):
    """Use only the relative layer weights and exposed DMA fractions from Nsight."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = list(db.execute("""SELECT start,end,globalTid,text FROM NVTX_EVENTS
             WHERE text IN ('ifn_pair_step','ifn_stage_joint') ORDER BY start"""))
        windows = joint_windows(events, 127, 8, rows=2)
        bounds = events[0][0], max(e[1] for e in events)
        starts = defaultdict(list)
        ends = defaultdict(list)
        for a,b,tid,label in db.execute("""SELECT start,end,globalTid,text FROM NVTX_EVENTS
              WHERE text IN ('ifn_stage_layer','ifn_stage_device_convolution') ORDER BY start"""):
            if label == "ifn_stage_layer":
                starts[tid].append(a)
            else:
                ends[tid].append(b)
        actions = [[], []]
        tiers = run["decode_expert_tiers"]
        stream = expert_events(db, bounds, True)
        for a,b,g,source,size in checked_stage_events(stream, tiers, data["decode_stage"]["chunk_mib"] << 20):
            actions[g].append((a,b,source,size))
    result = []
    workers = [tid for _,_,tid in windows[0][::24][:4]]
    if len(set(workers)) != 4 or any(len(starts[t]) != 48*127 or len(ends[t]) != 96*127 for t in workers):
        raise ValueError("Incomplete per-layer events")
    for gpu, spans in enumerate(windows):
        amounts = expert_uploads([(a,b) for a,b,_ in spans], actions[gpu])
        if sum(x["pinned_bytes"] for x in amounts) != tiers[gpu]["staged_upload_bytes"]:
            raise ValueError("Transfer count mismatch")
        chunks = []
        for i, ((a,b,t), amount) in enumerate(zip(spans, amounts, strict=True)):
            dispatch, layer = divmod(i, 24)
            j = (dispatch//4)*48 + gpu*24 + layer
            begin = starts[t][j]
            end = starts[t][j+1] if layer < 23 else ends[t][2*j+1]
            dma = amount["exposed_s"]
            duration = (end-begin)*1e-9
            if t != workers[dispatch%4] or not begin <= a < b <= end or not 0 <= dma < duration:
                raise ValueError("Layer or pair mismatch")
            if layer == 0:
                chunks.append([])
            chunks[-1].append((duration, dma))
        result.append(chunks)
    return result


def demands(run, shapes, factor=1.0):
    """Fit each 24-layer stage to its unprofiled service cost. Keep head separate."""
    work = []
    for group, spans in enumerate(run["stage_spans"]):
        sequence = []
        for step in range(len(spans)//3):
            for gpu in (0, 1):
                _, a, b = spans[3*step+gpu]
                if not gpu:
                    b = run["handoff_complete"][group][step]
                shape = shapes[gpu][step*4+group]
                scale = (b-a)/sum(dt for dt,_ in shape)
                # Center each exposed transfer in its layer. Coalesce
                # adjacent compute when the layer has no exposed upload.
                segments = [0.]
                for dt, dma in shape:
                    copy = min(dt, dma*factor)*scale
                    compute = dt*scale-copy
                    if copy:
                        segments[-1] += compute/2
                        segments.extend((copy, compute/2))
                    else:
                        segments[-1] += compute
                sequence.append((gpu, segments))
            _, a, b = spans[3*step+2]
            sequence.append((0, [b-a]))
        work.append(sequence)
    return work

def simulate(work, slots, switch=0., extra=0., *, fair=False, dispatch=None):
    """One compute owner and one serialized DMA queue per GPU, FIFO admission."""
    from heapq import heappop, heappush

    if (len(slots) != 2 or any(n not in (1, 2) for n in slots) or switch < 0 or extra < 0
            or not work or any(not seq or len(seq)%3 for seq in work)):
        raise ValueError("Invalid schedule")
    # Events are compute completions. A posted copy retains its slot,
    # even if it queues behind another transfer on this device.
    events = []
    waiting = [[], []]
    active = [{}, {}]
    busy = [False, False]
    dma_end = [0., 0.]
    last = [None, None]
    changes = [0, 0]
    emissions = [[] for _ in work]
    for group in range(len(work)):
        for phase, (gpu, segments) in enumerate(work[group]):
            if (gpu != (0, 1, 0)[phase%3] or len(segments)%2 != 1
                    or any(dt < 0 for dt in segments) or sum(segments) <= 0):
                raise ValueError("Invalid stage service")
        waiting[0].append((group, 0))
    now = 0.
    while True:
        while events and events[0][0] <= now:
            _, gpu, key, index = heappop(events)
            busy[gpu] = False
            group, phase = key
            segments = work[group][phase][1]
            if index+1 < len(segments):
                dma_end[gpu] = max(now, dma_end[gpu]) + segments[index+1]*(1+extra)
                active[gpu][key] = (dma_end[gpu], index+2)
            else:
                del active[gpu][key]
                if not active[gpu]:
                    last[gpu] = None
                if phase%3 == 2:
                    emissions[group].append(now)
                if phase+1 < len(work[group]):
                    waiting[work[group][phase+1][0]].append((group, phase+1))
        wake = []
        for gpu in (0, 1):
            if busy[gpu]:
                continue
            live = active[gpu]
            while waiting[gpu] and len(live) < slots[gpu]:
                # Never consume a slot for a blocked head. Otherwise two
                # faster groups could prevent the slowest from finishing.
                position = 0
                if fair and gpu == 0:
                    minimum = min(len(times) for times, seq in zip(emissions, work, strict=True)
                                  if len(times)*3 < len(seq))
                    position = next((i for i, (_, phase) in enumerate(waiting[gpu])
                                     if phase%3 != 2 or phase//3 <= minimum), None)
                    if position is None:
                        break
                live[waiting[gpu].pop(position)] = (now, 0)
            for key, (ready, index) in live.items():
                if ready > now:
                    wake.append(ready)
                    continue
                group, phase = key
                if dispatch is not None and phase%3 != 2:
                    dispatch[gpu].append((group, phase//3, index//2))
                dt = work[group][phase][1][index]
                if last[gpu] is not None and last[gpu] != key:
                    dt += switch
                    changes[gpu] += 1
                last[gpu] = key
                heappush(events, (now+dt, gpu, key, index))
                busy[gpu] = True
                break
        if events:
            wake.append(events[0][0])
        if not wake:
            break
        now = min(wake)
    if any(len(row)*3 != len(seq) for row, seq in zip(emissions, work, strict=True)):
        raise ValueError("Incomplete simulation")
    return now, emissions, changes


def reprice(order, gpu, shapes, visits):
    """Expand compute segments back to visits. A suspended pair keeps its picks."""
    pending = {}
    reserved = []
    reordered = []
    for group, step, segment in order:
        key = group, step
        row = visits[key]
        cuts = [-1] + [i for i, (_, dt) in enumerate(shapes[step*4+group]) if dt] + [len(row)]
        if segment:
            expected, _ = pending.pop(key)
            if segment != expected:
                raise ValueError("Invalid resume order")
        if len(pending) > 1:
            raise ValueError("Too many live pairs")
        held = next((banks for _, banks in pending.values()), set())
        stop = cuts[segment+1]
        for j in range(cuts[segment]+1, min(stop+1, len(row))):
            layer, picks, missing = row[j]
            if layer != gpu*24+j:
                raise ValueError("Misaligned expert visit")
            reordered.append((layer, picks, missing))
            reserved.append(held)
        if stop < len(row):
            pending[key] = segment+1, {(layer, e) for e in picks}
    if pending or len(reordered) != sum(map(len, visits.values())):
        raise ValueError("Incomplete visit order")
    return reordered, reserved


def traffic(root, data, run, shapes):
    from replay_small_stages import account, pair_inputs, replay
    source, recorded = panel(root / "protected/pair8192/interleaved.json", "coupled")
    if data["prompts"] != source["prompts"] or any(
            x["tokens"] != y["tokens"] or x["logits_sha256"] != y["logits_sha256"]
            for x,y in zip(run["lanes"], recorded["lanes"], strict=True)):
        raise ValueError("Unmatched route trace")
    trace = json.loads((root / "routes1.json").read_text())
    _, halves, seeds = pair_inputs(trace, recorded, 127)
    for gpu, stage in enumerate(trace["gpus"]):
        account(stage, gpu, recorded["decode_expert_tiers"][gpu], 1016)
    for slots in ((1,1), (2,2)):
        dispatch = [[], []]
        simulate(demands(run, shapes), slots, 50e-6, fair=True, dispatch=dispatch)
        for gpu, stage in enumerate(trace["gpus"]):
            sequence, held = reprice(dispatch[gpu], gpu, shapes[gpu], halves[gpu])
            if slots[gpu] == 1 and (sequence != list(map(tuple,stage["visits"])) or any(held)):
                raise ValueError("Control visit order changed")
            for scratch in (0, 256, 1024):
                arm = dict(stage, visits=sequence, final=stage["final"]-(scratch << 20))
                stats = replay(arm, seeds[gpu], reserved=held)
                print(json.dumps(dict(gpu=gpu, slots=slots[gpu], reserved_visits=sum(map(bool, held)),
                                      scratch_mib=scratch, upload_mib=stats["upload"]/2**20/1016)))


def compare(trace, paths, routes=None):
    data, run = panel(trace.with_suffix("") / "interleaved.json")
    shapes = layers(trace, data, run)
    for path in paths:
        sample, trial = panel(path)
        if data["prompts"] != sample["prompts"] or any(
                x[k] != y[k] for x,y in zip(run["lanes"], trial["lanes"], strict=True)
                for k in ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks")):
            raise ValueError("Unmatched input or result")
        if routes:
            traffic(routes, data, trial, shapes)
            continue
        start = min(row[0][1] for row in trial["stage_spans"])
        stop = max(row[-1][2] for row in trial["stage_spans"])
        overhead = trial["decode_seconds"] - (stop-start)
        for factor in (1., 0.5, 1.5):
            work = demands(trial, shapes, factor)
            for slots in ((1,1), (2,1), (1,2), (2,2)):
                costs = [(0, 0.)]
                if slots == (2,2):
                    costs.extend([(10, 0.), (50, 0.), (100, 0.), (50, .1), (50, .25), (50, .5)])
                policies = [(dt, extra, False) for dt, extra in costs]
                if slots == (2,2):
                    policies.extend((dt, extra, True) for dt, extra in costs)
                for delay, extra, fair in policies:
                    elapsed, emitted, changes = simulate(work, slots, delay*1e-6, extra, fair=fair)
                    gaps = sorted(b-a for lane in emitted for a,b in zip(lane,lane[1:]))
                    progress = [0]*len(emitted)
                    lead = 0
                    for _, group in sorted((t, i) for i, times in enumerate(emitted) for t in times):
                        progress[group] += 1
                        lead = max(lead, max(progress)-min(progress))
                    links = [tier["expert_upload_bytes"]*(1+extra)/2**30/elapsed
                             for tier in trial["decode_expert_tiers"]]
                    print(json.dumps(dict(path=str(path), slots=slots, scale=factor, switch_us=delay,
                                          extra=extra, fair=fair, gib_s=links, lead=lead,
                                          changes=changes, seconds=elapsed+overhead,
                                          measured=trial["decode_seconds"], tps=1016/(elapsed+overhead),
                                          p99_ms=1000*gaps[int(.99*len(gaps))],
                                          max_gap_ms=1000*gaps[-1])), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("controls", nargs="+", type=Path)
    parser.add_argument("--routes", type=Path, help="Reprice recorded routes with live banks protected")
    args = parser.parse_args()
    compare(args.trace, args.controls, args.routes)
