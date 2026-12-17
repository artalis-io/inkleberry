#!/usr/bin/env python3
"""Attribute grouped Small decode uploads and replay stage-local cache choices."""
import argparse
from collections import Counter, OrderedDict
import json
from math import isqrt
from pathlib import Path

from bound_small_turnover import floor
from inkling2_small_blocks import resident_bytes
from replay_small_admission import WindowFrequency


def weight(key):
    return resident_bytes(key[0])


def account(stage, gpu, tier, transitions):
    """Check actual first visits, reloads and counters before simulating anything."""
    start = {tuple(key) for key in stage["start"]}
    if (len(start) != len(stage["start"]) or any(not (0 <= l < 48 and 0 <= e < 384) for l, e in start)
            or sum(map(weight, start)) != stage["payload"] or stage["payload"] <= 0):
        raise ValueError("Invalid initial payload")
    if len(stage["visits"]) * 2 != transitions * 24 or not transitions:
        raise ValueError("Incomplete paired routes")
    if stage["final"] < stage["payload"]:
        raise ValueError("Growing-capacity model requires a nondecreasing endpoint")
    seen = set()
    counts = Counter(compulsory=0, lost_initial=0, reload=0, uploaded=0, misses=0, mx=0)
    groups = [start]
    for i, (layer, picks, missing) in enumerate(stage["visits"]):
        if (layer != gpu*24 + i % 24 or len(picks) != 16
                or any(not 0 <= e < 384 for e in picks)
                or len(set(picks[:8])) != 8 or len(set(picks[8:])) != 8
                or len(set(missing)) != len(missing) or not set(missing) <= set(picks)):
            raise ValueError("Invalid ordered pair")
        active = {(layer, e) for e in picks}
        misses = {(layer, e) for e in missing}
        if (active - start - seen) - misses:
            raise ValueError("Impossible hit")
        groups.append(active)
        for key in misses:
            kind = "reload" if key in seen else "lost_initial" if key in start else "compulsory"
            counts[kind] += weight(key)
            counts["uploaded"] += weight(key)
            counts["misses"] += 1
            if layer >= 40:
                counts["mx"] += weight(key)
        seen.update(active)
    if (tier["gpu"] != gpu or counts["uploaded"] != tier["expert_upload_bytes"]
            or counts["mx"] != tier["mxfp8_upload_bytes"] or counts["misses"] != tier["misses"]
            or tier["hits"] + tier["misses"] != transitions*192):
        raise ValueError("Trace disagrees with device counters")
    # Start with exactly the recorded resident set, then charge only demand.
    # This bound assumes fixed final capacity and permits partial-byte eviction.
    counts["local_initial"] = sum(weight(k) for k in start if k[0]//24 == gpu)
    counts["initial"] = stage["payload"]
    counts["final"] = stage["final"]
    counts["distinct"] = sum(map(weight, seen))
    counts["fixed_floor"] = floor(groups, stage["final"], weight)["empty"] - stage["payload"]
    return dict(counts)


def replay(stage, seeds):
    """Use the driver's frequency queues and 32-slot search at a fixed payload."""
    order = OrderedDict((tuple(k), (None, weight(k))) for k in stage["start"])
    scores = WindowFrequency(match_slots=True)
    scores.scores.update(seeds)
    for k in order:
        scores.queues[seeds.get(k, 0)][k] = None
    # Grant observed growth up front to every policy. A final allocation is
    # a sensitivity assumption, not a measured per-visit available budget.
    free = stage["final"] - stage["payload"]
    moved = fresh = 0
    for layer, picks, _ in stage["visits"]:
        size = resident_bytes(layer)
        held = {(layer, e) for e in picks}
        for e in picks:
            key = layer, e
            if key in order:
                order.move_to_end(key)
            else:
                matched = False
                while free < size:
                    victim = scores.victim(held, entries=order, reuse_bytes=size)
                    scores.forget(victim)
                    n = order.pop(victim)[1]
                    free += n
                    matched = n == size
                fresh += not matched
                moved += size
                free -= size
                order[key] = (None, size)
            scores.touch(key, order, False)
    return dict(upload=moved, fresh=fresh)


def analyze(trace, run, prompts, outputs):
    lanes = run["lanes"]
    if (len(lanes) not in (4, 8) or len(prompts) != len(lanes) or outputs < 2
            or any(len(lane["tokens"]) != outputs for lane in lanes)
            or run["cache_trial"] != "stage-local-sqrt7-match32"):
        raise ValueError("Expected complete paired stage-local decode")
    transitions = len(lanes) * (outputs - 1)
    demand = trace["demand"]
    if len(demand) != 48 or len(trace["gpus"]) != 2 or len(run["decode_expert_tiers"]) != 2:
        raise ValueError("Invalid stage geometry")
    total = sum(map(len, prompts)) * 8
    for row in demand:
        if (not total or any(type(n) is not int or n <= 0 or not 0 <= int(k) < 384
                             or k != str(int(k)) for k, n in row.items()) or sum(row.values()) != total):
            raise ValueError("Prompt demand does not cover this cohort")
    output = []
    for gpu, stage in enumerate(trace["gpus"]):
        stats = account(stage, gpu, run["decode_expert_tiers"][gpu], transitions)
        local = {(l, int(e)): n for l, row in enumerate(demand) if l//24 == gpu for e, n in row.items()}
        stats["saturated"] = sum(n >= 28**2 for n in local.values())
        stats["mean_saturated"] = sum(n // len(lanes) >= 28**2 for n in local.values())
        for scale in (1, 2, 4, 8):
            seeds = {k: 4 * min(7, isqrt(n // scale) // 4) for k, n in local.items()}
            stats[f"scale{scale}"] = replay(stage, seeds)
        stats["unseeded"] = replay(stage, {})
        output.append(stats)
    return dict(transitions=transitions, stages=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    if panel["tc_interleave"] != "stage-pairs":
        parser.error("Expected independent grouped stages")
    width = len(panel["runs"][0]["lanes"])
    if width * len(panel["runs"]) != len(panel["prompts"]):
        parser.error("Inconsistent prompt inventory")
    for i, run in enumerate(panel["runs"]):
        trace = json.loads((args.directory / f"routes{i}.json").read_text())
        prompts = panel["prompts"][i*width:(i+1)*width]
        print(json.dumps(analyze(trace, run, prompts, panel["generate"])), flush=True)
