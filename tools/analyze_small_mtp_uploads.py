#!/usr/bin/env python3
"""Attribute staged MTP1 uploads to the first row and exclusive proposal demand."""
import argparse
from collections import Counter
import json
from math import isqrt
from pathlib import Path

from analyze_small_pair_uploads import fill_causes
from inkling2_small_blocks import resident_bytes
from replay_small_continuation import replay
from replay_small_stages import replay as frequency


def route_variants(routes, paired):
    """Keep actual target routes. The optional final local row has no route record."""
    useful, gated, real = [], [], []
    for i, block in enumerate(paired):
        layers = routes[i*48:(i+1)*48]
        if len(layers) != 48 or any(l != j or len(ids) != 16 for j, (l, ids, *_) in enumerate(layers)):
            raise ValueError("Invalid temporal layers")
        rows = 1 + block["accepted"]
        for row in range(rows):
            useful.append([ids[8*row:8*row+8] for _, ids, *_ in layers])
        for _, ids, *_ in layers:
            real.append(ids)
            gated.append(ids[:8*rows])
    yield "actual", real
    yield "gated", gated
    for depth in (1, 2, 4):
        packed = []
        for offset in range(0, len(useful), depth):
            for picks in zip(*useful[offset:offset+depth], strict=True):
                packed.append([e for row in picks for e in row])
        yield f"depth{depth}", packed


def packing_cost(trace, paired, capacities, *, packing):
    """Replay useful rows at identical residency, including perfect-draft sensitivities."""
    result = {}
    for name, rows in route_variants(trace["routes"], paired):
        operands = sum(len(set(ids))*resident_bytes(i % 48) for i, ids in enumerate(rows))
        uploads = []
        for gpu, capacity in enumerate(capacities):
            demand = {(l, int(e)): n for l, row in enumerate(trace["demand"])
                      for e, n in row.items() if int(e) % 2 == gpu}
            seeds = {k: 4 * min(7, isqrt(n) // 4) for k, n in demand.items()}
            visits = [(i % 48, [e for e in ids if e % 2 == gpu], None) for i, ids in enumerate(rows)]
            start = sorted(map(tuple, trace["initial"][gpu]), key=lambda k: demand.get(k, 0))
            stage = dict(start=start, visits=visits, payload=capacity, final=capacity)
            uploads.append(frequency(stage, seeds)["upload"])
        result[name] = dict(uploads=uploads, operands=operands, passes=len(rows)//48)
        if not packing:
            break
    return result


def attribute(trace, run, previous_tail=(0, 0), *, packing=False):
    # A previous local tail can leave extra copies on the layer owner.
    # No stripe hit can use these. Exclude both keys and occupancy from
    # the fixed-capacity comparison, and bound them by observed tail bytes.
    initial = []
    excluded = 0
    for gpu, (keys, limit) in enumerate(zip(trace["initial"], previous_tail, strict=True)):
        local = [(l, e) for l, e in keys if e % 2 != gpu]
        size = sum(resident_bytes(l) for l, _ in local)
        if (len(set(local)) != len(local) or size > limit or
                any(l // 24 != gpu or not 0 <= e < 384 for l, e in local)):
            raise ValueError("Unexplained off-stripe occupancy")
        excluded += size
        initial.append([(l, e) for l, e in keys if e % 2 == gpu])
    trace = dict(trace, initial=initial)
    blocks = run["blocks"]
    paired = [b for b in blocks if b["rows"] == 2]
    if (not paired or blocks[:len(paired)] != paired or len(blocks) > len(paired)+1
            or len(trace["routes"]) != 48*len(paired)
            or len(trace["decode_fills"]) != len(trace["routes"])):
        raise ValueError("Incomplete paired trace")
    tail = [0, 0]
    if len(blocks) > len(paired):
        last = blocks[-1]
        if last["rows"] != 1 or last["proposals"] or last["discarded"] or last["accepted"]:
            raise ValueError("Invalid local tail")
        tail = last["upload_bytes"]
    totals = [n-t for n, t in zip(run["decode_upload_bytes"], tail, strict=True)]
    tiers = [dict(gpu=g, expert_upload_bytes=n, misses=0) for g, n in enumerate(totals)]
    result = Counter(off_stripe=excluded, tail=sum(tail), rejected_only=0, accepted_only=0, shared=0, anchor_only=0,
                     rejected_reused=0, paired=sum(totals), critical=0, rejected_critical=0)
    # A speculative fill can subsequently serve a retained row. Count it once
    # only if that later access hits without an intervening reload.
    pending = set()
    for i, block in enumerate(paired):
        if len(block["proposals"]) != 1 or block["discarded"] != 1-block["accepted"]:
            raise ValueError("Invalid proposal disposition")
        uploaded = [0, 0]
        for j in range(48*i, 48*(i+1)):
            layer, ids, *_ = trace["routes"][j]
            size = resident_bytes(layer)
            first, second = set(ids[:8]), set(ids[8:])
            useful = first if block["discarded"] else first | second
            counts, retained = [], []
            for gpu, fills in enumerate(trace["decode_fills"][j]):
                counts.append(len(fills))
                retained.append(sum(e in useful for _, e in fills))
                uploaded[gpu] += len(fills)*size
                tiers[gpu]["misses"] += len(fills)
                for key in map(tuple, fills):
                    pending.discard(key)
                    e = key[1]
                    if e in first:
                        result["shared" if e in second else "anchor_only"] += size
                    elif block["discarded"]:
                        result["rejected_only"] += size
                        pending.add(key)
                    else:
                        result["accepted_only"] += size
            for e in useful:
                if (layer, e) in pending:
                    result["rejected_reused"] += size
                    pending.remove((layer, e))
            result["critical"] += max(counts)*size
            result["rejected_critical"] += (max(counts)-max(retained))*size
        if uploaded != block["upload_bytes"]:
            raise ValueError("Block upload mismatch")
    fill_causes(trace, len(paired), tiers)
    if sum(result[k] for k in ("shared", "anchor_only", "accepted_only", "rejected_only")) != sum(totals):
        raise ValueError("Unattributed bytes")
    result["steps"] = sum(b["rows"]-b["discarded"] for b in blocks)
    if result["steps"] != len(run["tokens"])-1:
        raise ValueError("Incomplete committed sequence")

    # Compare like capacities. The real allocator can grow after prompt teardown.
    model = replay(trace, len(paired), totals)
    result["lru"] = sum(model["uploads"])
    costs = packing_cost(trace, paired, model["initial_bytes"], packing=packing)
    result["frequency"] = sum(costs["actual"]["uploads"])
    if packing:
        result["packing"] = costs
    return dict(result)


def analyze(control, capture, *, packing=False):
    source = json.loads((control / "verification.json").read_text())
    trial = json.loads((capture / "verification-trace.json").read_text())
    baseline, runs = source.pop("runs"), trial.pop("runs")
    if (trial.pop("diagnostic", None) != "mtp-routes-v1" or trial != source
            or trial.get("target_experts") != "temporal-stripe-keep4-v1" or not trial.get("target_stage")
            or not runs or len(baseline) != len(runs)):
        raise ValueError("Mismatched MTP profile")
    previous_tail = (0, 0)
    for i, (ref, run) in enumerate(zip(baseline, runs, strict=True)):
        if any(ref[k] != run[k] for k in ("case", "prompt", "tokens", "logits_sha256",
                                           "prefill_logits_sha256", "tc_picks", "remote_picks")):
            raise ValueError("Mismatched target")
        for a, b in zip(ref["blocks"], run["blocks"], strict=True):
            if any(a[k] != b[k] for k in ("rows", "accepted", "proposals", "correction", "discarded")):
                raise ValueError("Mismatched draft")
        trace = json.loads((capture / f"routes-{i}.json").read_text())
        if any(sum(row.values()) != 8*len(run["prompt"]) for row in trace["demand"]):
            raise ValueError("Incomplete prompt counts")
        yield dict(run=i, **attribute(trace, run, previous_tail, packing=packing))
        last = run["blocks"][-1]
        previous_tail = last["upload_bytes"] if last["rows"] == 1 else (0, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--packing", action="store_true", help="Compare actual and perfect temporal packing")
    args = parser.parse_args()
    for row in analyze(args.control, args.capture, packing=args.packing):
        print(json.dumps(row))
