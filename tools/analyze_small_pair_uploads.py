#!/usr/bin/env python3
"""Attribute expert uploads in striped solo or paired Small decode."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from inkling2_small_blocks import resident_bytes
from replay_small_continuation import replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_tc_pair import qualify


def account(trace, steps, actual, *, striped, solo=False):
    """Count first fills at the executing GPU and bytes beyond those fills."""
    if trace.get("striped", False) != striped or trace.get("width", 1) != (2 if striped and not solo else 1):
        raise ValueError("Unexpected route layout")
    stats = replay(trace, steps, actual, mode="protected" if striped else "local")
    initial = [set(map(tuple, keys)) for keys in trace["initial"]]
    seen = set()
    rows = [Counter(first=0, remote=0, extra=0, total=0) for _ in range(48)]
    for layer, ids, uploaded, *_ in trace["routes"]:
        size = resident_bytes(layer)
        first = 0
        for e in ids:
            key = (layer, e)
            if key in seen:
                continue
            seen.add(key)
            gpu = e % 2 if striped else int(layer >= 24)
            if key not in initial[gpu]:
                first += size
                if key in initial[1-gpu]:
                    rows[layer]["remote"] += size
        if not first <= uploaded <= len(set(ids)) * size:
            raise ValueError("Upload inconsistent with initial ownership and routes")
        rows[layer].update(first=first, extra=uploaded-first, total=uploaded)
    if sum(r["first"] for r in rows) != stats["compulsory"]:
        raise ValueError("First fills differ from replay")
    return rows


def fill_causes(trace, steps, tiers, *, solo=False, timing=None):
    """Classify actual decode misses by first demand and previous use."""
    actual = [t["expert_upload_bytes"] for t in tiers]
    if [t["gpu"] for t in tiers] != [0, 1] or "decode_fills" not in trace:
        raise ValueError("Missing striped fill evidence")
    layers = account(trace, steps, actual, striped=True, solo=solo)
    initial = [set(map(tuple, keys)) for keys in trace["initial"]]
    counts = [0, 0]
    totals = [0, 0]
    mx = [0, 0]
    previous = {}
    windows = [Counter() for _ in range((steps + 127) // 128)]
    buckets = {}
    groups = []
    if timing is not None:
        if len(timing) != steps or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                                     for t in timing):
            raise ValueError("Invalid untraced decode intervals")
        slow = set(sorted(range(steps), key=timing.__getitem__, reverse=True)[:(steps + 19) // 20])
        for step in range(steps):
            bucket = ("early" if step < 128 else "later") + ("_tail" if step in slow else "_rest")
            groups.append(buckets.setdefault(bucket, Counter()))
            groups[-1]["steps"] += 1
    if "fill_ns" in trace and len(trace["fill_ns"]) != len(trace["routes"]):
        raise ValueError("Missing striped refill timing")
    for index, (route, fills) in enumerate(zip(trace["routes"], trace["decode_fills"], strict=True)):
        layer, ids, uploaded, *_ = route
        step = index // 48
        size = resident_bytes(layer)
        selected = {(layer, e) for e in ids}
        loaded = set()
        if len(fills) != 2:
            raise ValueError("Expected both uploaders")
        for gpu, keys in enumerate(fills):
            for key in map(tuple, keys):
                if key not in selected or key in loaded or key[1] % 2 != gpu:
                    raise ValueError("Invalid striped fill identity")
                loaded.add(key)
                counts[gpu] += 1
                totals[gpu] += size
                if layer >= 40:
                    mx[gpu] += size
                if key in previous:
                    cause = "reload"
                    gap = step - previous[key]
                    band = ("1_8" if gap <= 8 else "9_32" if gap <= 32 else
                            "33_128" if gap <= 128 else "over_128")
                    layers[layer]["reload_" + band] += size
                elif key in initial[gpu]:
                    cause = "lost_prompt"
                else:
                    cause = "compulsory"
                layers[layer][cause] += size
                windows[step // 128][cause] += size
                if groups:
                    key_name = cause
                    if cause == "reload":
                        key_name = "recent" if step - previous[key] <= 32 else "older"
                    groups[step][key_name] += size
        if (len(loaded) * size != uploaded or
                any(k not in previous and k not in initial[k[1] % 2] and k not in loaded for k in selected)):
            raise ValueError("Missing or inconsistent route fills")
        # Owner and peer must join before advancing. Equal-rate links
        # can overlap at most the smaller stripe within this callback.
        a, b = map(len, fills)
        layers[layer]["larger_stripe_bytes"] += max(a, b) * size
        kind = "dual" if a and b else "single" if a or b else "resident"
        layers[layer][kind + "_callbacks"] += 1
        if "fill_ns" in trace:
            start, end, left, right = trace["fill_ns"][index]
            if (type(start) is not int or type(end) is not int or start < 0
                    or not 0 <= end - start <= route[3] or len(left) != a or len(right) != b):
                raise ValueError("Invalid striped refill timing")
            for calls in (left, right):
                last = start
                for enter, leave in calls:
                    if type(enter) is not int or type(leave) is not int or not last <= enter <= leave <= end:
                        raise ValueError("Invalid striped upload timing")
                    last = leave
            # Upload calls include CPU staging and allocation. Count a
            # simultaneous interval only once in the union.
            tail = start
            layers[layer][kind + "_refill_ns"] += end - start
            for enter, leave in sorted(left + right):
                overlap = max(0, min(tail, leave) - enter)
                layers[layer][kind + "_upload_ns"] += leave - enter - overlap
                layers[layer][kind + "_overlap_ns"] += overlap
                tail = max(tail, leave)
        previous.update(dict.fromkeys(selected, step))
    if (totals != actual or counts != [t["misses"] for t in tiers]
            or solo and mx != [t["mxfp8_upload_bytes"] for t in tiers]):
        raise ValueError("Fill evidence disagrees with device counters")
    result = dict(layers=layers, windows=windows)
    if timing is not None:
        result["tail_bytes"] = buckets
    return result


def compare(pair, left, right, steps, actual):
    traces = [pair, left, right]
    joint, a, b = [account(t, steps, counts, striped=i == 0)
                   for i, (t, counts) in enumerate(zip(traces, actual, strict=True))]
    for x, y, z in zip(*(t["routes"] for t in traces), strict=True):
        if x[1] != y[1] + z[1]:
            raise ValueError("Decode history differs between pair and isolated lanes")
    for row, other in zip(a, b, strict=True):
        row.update(other)
    return [dict(layer=i, serial=a[i], pair=joint[i]) for i in range(48)]


def ranked_start(trace, gpu):
    """Compare initial placements at observed payload. Never use future picks to seed slots."""
    from math import isqrt
    from replay_small_stages import replay as simulate, weight

    initial = list(map(tuple, trace["initial"][gpu]))
    capacity = sum(map(weight, initial))
    demand = {(layer, int(e)): n for layer, row in enumerate(trace["demand"])
              for e, n in row.items() if int(e) % 2 == gpu}
    seeds = {key: 4 * min(7, isqrt(n) // 4) for key, n in demand.items()}
    ranked = []
    left = capacity
    for key in sorted(demand, key=demand.get, reverse=True):
        if weight(key) <= left:
            ranked.append(key)
            left -= weight(key)

    visits = [(layer, [e for e in ids if e % 2 == gpu], None)
              for layer, ids, *_ in trace["routes"]]
    selected = {(layer, e) for layer, picks, _ in visits for e in picks}
    result = {}
    for name, keys in (("observed", initial), ("ranked", ranked)):
        stage = dict(start=keys, payload=sum(map(weight, keys)), final=capacity, visits=visits)
        result[name] = dict(payload=stage["payload"], first=sum(map(weight, selected.difference(keys))),
                            **simulate(stage, seeds))
    return result


def route_lookback(trace, tokens):
    """Optimistic byte coverage of actual refills after fill_causes validation.

    Step i consumes tokens[i] and produces tokens[i+1]. Grant perfect
    filtering of false positives and ignore eviction and available lead time.
    """
    routes = trace["routes"]
    if len(routes) != 48 * (len(tokens) - 1) or len(trace["decode_fills"]) != len(routes):
        raise ValueError("Incomplete lookback trace")
    last = {}
    counts = Counter(upload=0, previous=0, same_token=0, either=0)
    for step, token in enumerate(tokens[:-1]):
        earlier = last.get(token)
        for layer in range(48):
            i = step * 48 + layer
            if routes[i][0] != layer:
                raise ValueError("Out-of-order lookback trace")
            if not routes[i][2]:
                continue
            misses = {e for stripe in trace["decode_fills"][i] for _, e in stripe}
            previous = misses.intersection(routes[i - 48][1]) if step else set()
            same = misses.intersection(routes[earlier * 48 + layer][1]) if earlier is not None else set()
            size = resident_bytes(layer)
            counts.update(upload=routes[i][2], previous=len(previous) * size,
                          same_token=len(same) * size, either=len(previous | same) * size)
        last[token] = step
    return dict(counts)


def solo_causes(serial, trial, *, rank_start=False, tail=False):
    """Match untraced single-request outputs before attributing striped refills."""
    control, panel = [json.loads((d / "generation.json").read_text()) for d in (serial, trial)]
    original, runs = control.pop("runs"), panel.pop("runs")
    if (control != panel or panel.get("continuation") != "scalar-stripe-v1"
            or panel.get("layer_cut") != 24 or not runs or len(original) != len(runs)
            or len(panel["prompts"]) != (len(runs) if panel["prompt_turnover"] else 1)):
        raise ValueError("Mismatched striped solo configuration")
    for i, (baseline, run) in enumerate(zip(original, runs, strict=True)):
        steps = len(run["tokens"]) - 1
        if (steps < 1 or baseline.get("continuation_trace") or not run.get("continuation_trace")
                or any(run[k] != baseline[k] for k in ("tokens", "logits_sha256",
                                                       "prefill_logits_sha256", "tc_picks", "solo_remote"))):
            raise ValueError("Mismatched striped solo outputs")
        trace = json.loads((trial / f"continuation-{i}.json").read_text())
        prompt = panel["prompts"][i if panel["prompt_turnover"] else 0]
        picks = [0, 0]
        for row in trace["demand"]:
            if sum(row.values()) != 8 * len(prompt):
                raise ValueError("Incomplete prompt demand")
            for expert, count in row.items():
                picks[int(expert) % 2] += count
        if picks != run["tc_picks"]:
            raise ValueError("Prompt demand differs from dispatch")
        tiers = run["decode_expert_tiers"]
        selected = Counter(e % 2 for _, ids, *_ in trace["routes"] for e in ids)
        remote = sum(e % 2 != int(layer >= 24) for layer, ids, *_ in trace["routes"] for e in ids)
        if (remote != run["solo_remote"] or [t["gpu"] for t in tiers] != [0, 1]
                or any(t["hits"] + t["misses"] != selected[t["gpu"]] for t in tiers)):
            raise ValueError("Mismatched stripe selections")
        # Positions come from the uninstrumented arm. Cache contents can differ.
        timing = baseline.get("decode_seconds") if tail else None
        if tail and not isinstance(timing, list):
            raise ValueError("Missing untraced decode intervals")
        result = dict(run=i, steps=steps, **fill_causes(trace, steps, tiers, solo=True, timing=timing))
        result["lookback_bytes"] = route_lookback(trace, run["tokens"])
        if rank_start:
            result["placement"] = [ranked_start(trace, gpu) for gpu in range(2)]
        yield result


def analyze(serial, trial, *, causes=False):
    control = json.loads((serial / "generation.json").read_text())
    panel = json.loads((trial / "interleaved.json").read_text())
    qualify(control, panel)
    if panel["tc_interleave"] != "stripe" or panel["layer_cut"] != 24:
        raise ValueError("Expected 24/24 control and paired stripes")
    for i, run in enumerate(panel["runs"]):
        steps = run["paired_steps"]
        if any(len(lane["tokens"]) != steps+1 for lane in run["lanes"]):
            raise ValueError("Partial pair")
        if causes:
            if not run.get("continuation_trace"):
                raise ValueError("Missing continuation recording")
            trace = json.loads((trial / f"continuation-{i}.json").read_text())
            if sum(16 - len(set(row[1])) for row in trace["routes"]) != run["shared_picks"]:
                raise ValueError("Joint route overlap mismatch")
            yield dict(run=i, steps=steps, **fill_causes(trace, steps, run["decode_expert_tiers"]))
            continue
        traces, totals = [], []
        for directory, index, record in ((trial, i, run), (serial, 2*i, control["runs"][2*i]),
                                         (serial, 2*i+1, control["runs"][2*i+1])):
            if not record.get("continuation_trace"):
                raise ValueError("Missing continuation recording")
            traces.append(json.loads((directory / f"continuation-{index}.json").read_text()))
            totals.append([t["expert_upload_bytes"] for t in record["decode_expert_tiers"]])
        yield dict(run=i, steps=steps, layers=compare(*traces, steps, totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--causes", action="store_true",
                        help="Split actual paired fills by cause using a qualified serial control")
    parser.add_argument("--solo", action="store_true", help="Compare untraced and traced striped scalar generations")
    parser.add_argument("--rank-start", action="store_true", help="Model ranking by full prompt demand at fixed capacity")
    parser.add_argument("--tail", action="store_true", help="Group capture bytes by untraced slowest 5% positions")
    args = parser.parse_args()
    if args.tail and not args.solo:
        parser.error("--tail requires --solo")
    if args.rank_start and not args.solo:
        parser.error("--rank-start requires --solo")
    if args.solo and not args.causes:
        parser.error("--solo requires --causes")
    results = (solo_causes(args.serial, args.trial, rank_start=args.rank_start, tail=args.tail) if args.solo
               else analyze(args.serial, args.trial, causes=args.causes))
    for result in results:
        print(json.dumps(result))
