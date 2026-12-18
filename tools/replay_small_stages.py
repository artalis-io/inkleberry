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


def account(stage, gpu, tier, transitions, *, capacity=None, rows=2):
    """Check actual first visits, reloads and counters before simulating anything."""
    start = {tuple(key) for key in stage["start"]}
    if (len(start) != len(stage["start"]) or any(not (0 <= l < 48 and 0 <= e < 384) for l, e in start)
            or sum(map(weight, start)) != stage["payload"] or stage["payload"] <= 0):
        raise ValueError("Invalid initial payload")
    if rows not in (1, 2) or len(stage["visits"]) * rows != transitions * 24 or transitions <= 0:
        raise ValueError("Incomplete paired routes")
    if stage["final"] < stage["payload"]:
        raise ValueError("Growing-capacity model requires a nondecreasing endpoint")
    seen = set()
    counts = Counter(compulsory=0, lost_initial=0, reload=0, uploaded=0, misses=0, mx=0)
    groups = [start]
    for i, (layer, picks, missing) in enumerate(stage["visits"]):
        if (layer != gpu*24 + i % 24 or len(picks) != rows*8
                or any(not 0 <= e < 384 for e in picks)
                or any(len(set(picks[r*8:r*8+8])) != 8 for r in range(rows))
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
    if capacity is not None:
        if type(capacity) is not int or capacity < stage["final"]:
            raise ValueError("Invalid configured capacity")
        # Give decoding every configured byte, even if the allocator could
        # never make it available. Keep the actual pair visit order fixed.
        counts["capacity"] = capacity
        counts["fixed_at_cap"] = floor(groups, capacity, weight)["empty"] - stage["payload"]
        counts["ideal_at_cap"] = floor(groups[1:], capacity, weight)["optimistic"]
        if not (counts["ideal_at_cap"] <= counts["fixed_at_cap"] <= counts["uploaded"]):
            raise ValueError("Capacity bound disagrees with trace")
    return dict(counts)


class RollingFrequency(WindowFrequency):
    """Fixed prompt prior plus exact trailing stage-local selection counts."""

    def __init__(self, *, match_slots=False):
        from collections import deque
        super().__init__(match_slots=match_slots)
        self.recent = deque()
        self.counts = {}
        self.priors = {}

    def touch(self, key, entries, prompt):
        if prompt:
            raise ValueError("Decode only")
        self.recent.append(key)
        self.queues[self.scores.get(key, 0)].pop(key, None)
        prior = self.priors.setdefault(key, self.scores.get(key, 0))
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        score = min(31, prior + count * 4)
        self.scores[key] = score
        self.queues[score][key] = None
        if len(self.recent) > 128 * 192:
            old = self.recent.popleft()
            if old in entries:
                self.forget(old)
            self.counts[old] -= 1
            score = min(31, self.priors[old] + self.counts[old] * 4)
            self.scores[old] = score
            if old in entries:
                self.queues[score][old] = None


def replay(stage, seeds, *, rolling=False, resets=()):
    """Use the driver's frequency queues and 32-slot search at a fixed payload."""
    if rolling and resets:
        raise ValueError("Rolling history cannot use score resets")
    order = OrderedDict((tuple(k), (None, weight(k))) for k in stage["start"])
    policy = RollingFrequency if rolling else WindowFrequency
    scores = policy(match_slots=True)
    scores.scores.update(seeds)
    for k in order:
        scores.queues[seeds.get(k, 0)][k] = None
    # Grant observed growth up front to every policy. A final allocation is
    # a sensitivity assumption, not a measured per-visit available budget.
    free = stage["final"] - stage["payload"]
    moved = fresh = 0
    for index, (layer, picks, _) in enumerate(stage["visits"]):
        if index in resets:
            scores.reset(order)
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


def grouped_demand(stage, spans, gpu, seeds):
    """Model joint access at the same token ordinal. Never look across steps."""
    pairs = len(spans)
    if pairs not in (2, 4) or any(len(lane) != len(spans[0]) or len(lane) % 3 for lane in spans):
        raise ValueError("Incomplete paired timeline")
    # Trace visits are serialized on this device. Recover the pair and
    # ordinal before grouping so a fast pair cannot lend a future route.
    intervals = sorted((a, b, step, pair, device) for pair, lane in enumerate(spans)
                       for step, (device, a, b) in enumerate(lane[gpu::3]))
    visits = stage["visits"]
    if (len(intervals)*24 != len(visits) or any(device != gpu or not a < b
                                                for a, b, _, _, device in intervals)
            or any(left[1] > right[0] for left, right in zip(intervals, intervals[1:]))):
        raise ValueError("Invalid stage ownership")
    order = sorted(range(len(intervals)), key=lambda i: intervals[i][2:4])
    result = {}
    for width in (1, 2, 4):
        if width > pairs:
            break
        merged = []
        operands = unique = selected = 0
        for offset in range(0, len(order), width):
            workers = order[offset:offset+width]
            for layer in range(24*gpu, 24*gpu+24):
                picks = []
                for worker in workers:
                    actual, ids, _ = visits[worker*24 + layer%24]
                    if actual != layer:
                        raise ValueError("Unexpected layer order")
                    picks.extend(ids)
                merged.append((layer, picks, None))
                n = len(set(picks))
                selected += len(picks)
                unique += n
                operands += n * resident_bytes(layer)
        stats = replay(dict(stage, visits=merged), seeds)
        result[str(2*width)] = dict(**stats, operands=operands, unique=unique, selected=selected)
    return result


def paired_visits(stages, spans):
    # Match the two halves by sequence pair and transition, never by
    # chronological rank. The owners need not acquire pairs in the same order.
    orders = []
    halves = []
    for gpu, stage in enumerate(stages):
        order = sorted((a, pair, step) for pair, lane in enumerate(spans)
                       for step, (_, a, _) in enumerate(lane[gpu::3]))
        if len(order)*24 != len(stage["visits"]):
            raise ValueError("Incomplete stage timeline")
        orders.append([(pair, step) for _, pair, step in order])
        halves.append({key: stage["visits"][i*24:i*24+24] for i, key in enumerate(orders[-1])})
    if halves[0].keys() != halves[1].keys():
        raise ValueError("Unmatched layer halves")
    return orders, halves


def dispatch_order(pairs, steps, active, quantum):
    """Cycle through groups without advancing a pair past its next token."""
    if (len(pairs) not in (2, 4) or sorted(pairs) != list(range(len(pairs)))
            or active not in (1, 2) or steps < 1 or quantum < 1):
        raise ValueError("Invalid pair rotation")
    for start in range(0, steps, quantum):
        for i in range(0, len(pairs), active):
            for step in range(start, min(start + quantum, steps)):
                for pair in pairs[i:i + active]:
                    yield pair, step


def rotation_demand(trace, run, steps, quanta):
    """Hold pair membership and stage split fixed. Screen ordering and score resets."""
    from inkling2_small_tc_pair import stage_ownership

    width = len(run["lanes"])
    stage_ownership(run, width, paired=True)
    stages = trace["gpus"]
    orders, halves = paired_visits(stages, run["stage_spans"])
    pairs = width // 2
    if set(orders[0]) != {(p, i) for p in range(pairs) for i in range(steps)}:
        raise ValueError("Incomplete paired steps")
    scale = width if run["cache_trial"].endswith("-mean") else 1
    seeds = [{(l, int(e)): 4 * min(7, isqrt(n // scale) // 4)
              for l, row in enumerate(trace["demand"]) if l // 24 == gpu for e, n in row.items()}
             for gpu in range(2)]
    result = []
    # The single-pair extreme loses pipeline parallelism. At B=8
    # compare all three partitions that keep two pairs active.
    variants = [(tuple(range(pairs)), 1)]
    if pairs == 4:
        variants += [((0, 1, 2, 3), 2), ((0, 2, 1, 3), 2), ((0, 3, 1, 2), 2)]
    for sequence, active in variants:
        for quantum in quanta:
            order = list(dispatch_order(sequence, steps, active, quantum))
            last = [-1] * pairs
            wait = 0
            for index, (pair, _) in enumerate(order):
                wait = max(wait, index - last[pair] - 1)
                last[pair] = index
            # At a group switch, retire scores but keep the resident
            # bytes in place. The final rotation may be shorter.
            resets = {i * 24 for i, (p, step) in enumerate(order)
                      if i and p in sequence[::active] and step % quantum == 0}
            arms = []
            for gpu in range(2):
                visits = [visit for key in order for visit in halves[gpu][key]]
                stage = dict(stages[gpu], visits=visits)
                arm = replay(stage, seeds[gpu])
                if quantum > 1:
                    arm["reset"] = replay(stage, seeds[gpu], resets=resets)
                arms.append(arm)
            result.append(dict(sequence=sequence, active=active, quantum=quantum,
                               max_skipped=wait, devices=arms))
    return result


def recut(stages, spans, cut):
    """Move complete layers. Keep each owner's observed pair service order."""
    if type(cut) is not int or not 0 < cut < 48:
        raise ValueError("Invalid layer split")
    orders, halves = paired_visits(stages, spans)
    for order, section in zip(orders, (slice(0, cut), slice(cut, 48)), strict=True):
        yield [(layer, picks, None) for key in order
               for layer, picks, _ in (halves[0][key] + halves[1][key])[section]]


def split_demand(trace, run, cuts):
    """Traffic sensitivity only. Fixed per-device payload, no free migration."""
    from inkling2_small_tc_pair import stage_ownership

    width = len(run["lanes"])
    ownership = stage_ownership(run, width, paired=True)
    stages = trace["gpus"]
    scores = {(l, int(e)): 4 * min(7, isqrt(n // width) // 4)
              for l, row in enumerate(trace["demand"]) for e, n in row.items()}
    result = {}
    for cut in cuts:
        arms = []
        for gpu, visits in enumerate(recut(stages, run["stage_spans"], cut)):
            seeds = {k: v for k, v in scores.items() if (k[0] >= cut) == gpu}
            arm = replay(dict(stages[gpu], visits=visits), seeds)
            arm["operands"] = sum(len(set(ids))*resident_bytes(l) for l, ids, _ in visits)
            arms.append(arm)
        result[str(cut)] = arms
    return dict(observed=ownership, cuts=result)


def analyze(trace, run, prompts, outputs, *, grouping=False, cuts=(), capacities=(None, None)):
    lanes = run["lanes"]
    if (len(lanes) not in (4, 8) or len(prompts) != len(lanes) or outputs < 2
            or any(len(lane["tokens"]) != outputs for lane in lanes)
            or run["cache_trial"] not in ("stage-local-sqrt7-match32", "stage-local-sqrt7-match32-mean")):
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
    for gpu, (stage, capacity) in enumerate(zip(trace["gpus"], capacities, strict=True)):
        stats = account(stage, gpu, run["decode_expert_tiers"][gpu], transitions, capacity=capacity)
        local = {(l, int(e)): n for l, row in enumerate(demand) if l//24 == gpu for e, n in row.items()}
        stats["saturated"] = sum(n >= 28**2 for n in local.values())
        stats["mean_saturated"] = sum(n // len(lanes) >= 28**2 for n in local.values())
        for scale in (1, 2, 4, 8):
            seeds = {k: 4 * min(7, isqrt(n // scale) // 4) for k, n in local.items()}
            stats[f"scale{scale}"] = replay(stage, seeds)
            if scale == (len(lanes) if run["cache_trial"].endswith("-mean") else 1):
                stats["rolling"] = replay(stage, seeds, rolling=True)
            if grouping and scale == len(lanes):
                if len(run["stage_spans"])*2 != len(lanes):
                    raise ValueError("Missing paired ownership")
                stats["grouped"] = grouped_demand(stage, run["stage_spans"], gpu, seeds)
        stats["unseeded"] = replay(stage, {})
        output.append(stats)
    report = dict(transitions=transitions, stages=output)
    if cuts:
        report["split"] = split_demand(trace, run, cuts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--grouping", action="store_true", help="Compare joint layer demand at mean seed")
    parser.add_argument("--cuts", nargs="+", type=int, help="Layer splits to replay at fixed expert capacity")
    parser.add_argument("--quanta", nargs="+", type=int, help="Pair dispatch windows in transitions")
    parser.add_argument("--capacity", action="store_true", help="Bound traffic at configured VRAM limits")
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    if panel["tc_interleave"] != "stage-pairs":
        parser.error("Expected independent grouped stages")
    width = len(panel["runs"][0]["lanes"])
    if width * len(panel["runs"]) != len(panel["prompts"]):
        parser.error("Inconsistent prompt inventory")
    limits = (None, None)
    if args.capacity:
        limits = tuple(panel["cache"][k] << 20 for k in ("expert_vram_mib", "second_vram_mib"))
    for i, run in enumerate(panel["runs"]):
        trace = json.loads((args.directory / f"routes{i}.json").read_text())
        prompts = panel["prompts"][i*width:(i+1)*width]
        report = analyze(trace, run, prompts, panel["generate"], grouping=args.grouping,
                         cuts=args.cuts, capacities=limits)
        if args.quanta:
            report["rotations"] = rotation_demand(trace, run, panel["generate"] - 1, args.quanta)
        print(json.dumps(report), flush=True)
