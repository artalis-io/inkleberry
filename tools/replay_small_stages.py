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

    def rank(self, key, count):
        return min(31, self.priors[key] + count * 4)

    def touch(self, key, entries, prompt):
        if prompt:
            raise ValueError("Decode only")
        self.queues[self.scores.get(key, 0)].pop(key, None)
        self.priors.setdefault(key, self.scores.get(key, 0))
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        score = self.rank(key, count)
        self.scores[key] = score
        self.queues[score][key] = None
        self.advance(key, entries)

    def advance(self, key, entries):
        # A duplicate pick still consumes a position in the fixed request window.
        self.recent.append(key)
        if len(self.recent) > 128 * 192:
            old = self.recent.popleft()
            if old is None:
                return
            if old in entries:
                self.forget(old)
            self.counts[old] -= 1
            score = self.rank(old, self.counts[old])
            self.scores[old] = score
            if old in entries:
                self.queues[score][old] = None


def replay(stage, seeds, *, rolling=False, resets=(), ahead=0, bank_size=resident_bytes, reserved=None,
           unique=False, ranking=None):
    """Use the driver's frequency queues and 32-slot search at a fixed payload."""
    if reserved is not None and (ahead or len(reserved) != len(stage["visits"])):
        raise ValueError("Invalid in-flight reservations")
    if ranking is not None and (rolling or resets):
        raise ValueError("Independent ranking has its own update rules")
    if unique and not (rolling or isinstance(ranking, RollingFrequency)):
        raise ValueError("Duplicate credit requires rolling scores")
    if rolling and resets:
        raise ValueError("Rolling history cannot use score resets")
    order = OrderedDict((tuple(k), (None, bank_size(k[0]))) for k in stage["start"])
    policy = RollingFrequency if rolling else WindowFrequency
    scores = ranking if ranking is not None else policy(match_slots=True)
    scores.scores.update(seeds)
    for k in order:
        scores.queues[seeds.get(k, 0)][k] = None
    # Grant observed growth up front to every policy. A final allocation is
    # a sensitivity assumption, not a measured per-visit available budget.
    free = stage["final"] - stage["payload"]
    if bank_size is not resident_bytes:
        free += sum(weight(key) - entry[1] for key, entry in order.items())
    if free < 0:
        raise ValueError("Initial banks exceed replay budget")
    moved = fresh = 0
    protected = set()
    visits = stage["visits"]
    refresh = getattr(scores, "refresh", None)
    for index, (layer, picks, _) in enumerate(visits):
        if refresh:
            refresh(index, order)
        if index in resets:
            scores.reset(order)
        size = bank_size(layer)
        held = {(layer, e) for e in picks}
        if ahead and index % 24 == 0:
            # Offline only. Retain the next N stage-pair dispatches' picks.
            protected = {(l, e) for l, row, _ in visits[index+24:index+24*(ahead+1)] for e in row}
        if reserved is not None:
            protected = reserved[index]
            if not all(key in order for key in protected):
                raise ValueError("Missing in-flight bank")
        keep = held | protected if protected else held
        credited = set() if unique else None
        for e in picks:
            key = layer, e
            if credited is not None:
                if e in credited:
                    scores.advance(None, order)
                    continue
                credited.add(e)
            if key in order:
                order.move_to_end(key)
            else:
                matched = False
                while free < size:
                    safe = keep if reserved is not None or len(keep) < len(order) else held
                    victim = scores.victim(safe, entries=order, reuse_bytes=size)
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


def popularity(stage, prior, *, mode, horizon=128):
    """Fixed-capacity traffic experiment. Only the two oracle arms read ahead."""
    from heapq import heappop, heappush, heapify

    if mode not in ("forecast", "total", "remaining") or horizon not in (32, 128):
        raise ValueError("Invalid popularity model")
    visits = stage["visits"]
    # One access per bank per visit, including when both rows select it.
    if mode == "forecast":
        scores = dict(prior)
    else:
        scores = Counter((l, e) for l, picks, _ in visits for e in set(picks))
    current = {}
    heap = []
    stamp = 0

    def publish(key):
        nonlocal stamp
        stamp += 1
        entry = scores.get(key, 0), stamp, key
        current[key] = entry
        heappush(heap, entry)

    for key in stage["start"]:
        publish(tuple(key))
    free = stage["final"] - stage["payload"]
    moved = 0
    for i, (layer, picks, _) in enumerate(visits):
        keys = [(layer, e) for e in dict.fromkeys(picks)]
        # Exclude the whole active union until publication. Keep the oldest
        # touch first on ties. Charge whole banks, without format matching.
        for key in keys:
            if key not in current:
                free -= weight(key)
                moved += weight(key)
            else:
                del current[key]
        while free < 0:
            if not heap:
                raise ValueError("Active union exceeds stage capacity")
            entry = heappop(heap)
            key = entry[2]
            if entry == current.get(key):
                del current[key]
                free += weight(key)
        # Scale the new observation up rather than aging every stored score.
        # Renormalize periodically to keep the heap and exponent bounded.
        step = 2 * (i // 24)
        if i % 24 == 0 and step and step % (16 * horizon) == 0 and mode == "forecast":
            scores = {k: v / 65536 for k, v in scores.items()}
            current = {k: (v[0] / 65536, v[1], k) for k, v in current.items()}
            heap = list(current.values())
            heapify(heap)
        for key in keys:
            if mode == "forecast":
                scores[key] = scores.get(key, 0) + 2 ** ((step % (16 * horizon)) / horizon)
            elif mode == "remaining":
                scores[key] -= 1
            publish(key)
        if len(heap) > 2 * len(current):
            heap = list(current.values())
            heapify(heap)
    return moved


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


def pair_inputs(trace, run, steps):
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
    return pairs, halves, seeds


def pooled_demand(trace, run, steps):
    """Price a shared cache with free peer access under two stage serializations."""
    stages = trace["gpus"]
    _, halves, seeds = pair_inputs(trace, run, steps)
    prior = {**seeds[0], **seeds[1]}
    # Charge one copy of each bank, even when both prefill stripes retained it.
    banks = [dict.fromkeys(map(tuple, stage["start"])) for stage in stages]
    start = list(banks[0] | banks[1])
    payload = sum(map(weight, start))
    capacity = sum(stage["final"] for stage in stages)
    if capacity < payload:
        raise ValueError("Invalid shared capacity")
    result = dict(duplicate=sum(stage["payload"] for stage in stages) - payload,
                  remote=sum(weight(k) for k in start if k not in banks[k[0] // 24]))
    # Empty-start controls remove all placement and initial tie-order effects.
    def cold(stage, seed):
        return replay(dict(stage, start=[], payload=0), seed)["upload"]

    result["local_empty"] = sum(cold(s, prior) for s in stages)
    for label, edge in (("begin", 1), ("end", 2)):
        # The spans contain two layer owners and one head visit per pair step.
        # Neither edge gives measured times for individual layer accesses.
        events = sorted((span[edge], gpu, pair, step)
                        for pair, lane in enumerate(run["stage_spans"])
                        for gpu in (0, 1) for step, span in enumerate(lane[gpu::3]))
        visits = [row for _, gpu, pair, step in events for row in halves[gpu][pair, step]]
        groups = [start] + [{(layer, e) for e in picks} for layer, picks, _ in visits]
        shared = dict(start=start, payload=payload, final=capacity, visits=visits)
        result[label] = dict(fixed_floor=floor(groups, capacity, weight)["empty"] - payload,
                             frequency=replay(shared, prior)["upload"],
                             shared_empty=cold(shared, prior))
    return result


def temporal_demand(trace, run, steps, depths):
    """Assume every draft is correct. Compare identical turns with and without shared loads."""
    pairs, halves, seeds = pair_inputs(trace, run, steps)
    results = []
    for depth in depths:
        if depth not in (1, 2, 4, 8, 16):
            raise ValueError("Invalid temporal depth")
        turns = [list(range(start, min(start + depth, steps)))
                 for start in range(0, steps, depth)]
        arms = []
        for gpu, stage in enumerate(trace["gpus"]):
            separate, grouped = [], []
            for turn in turns:
                for pair in range(pairs):
                    passes = [halves[gpu][pair, i] for i in turn]
                    for block in passes:
                        separate.extend(block)
                    for j, visits in enumerate(zip(*passes, strict=True)):
                        layer = 24 * gpu + j
                        if any(l != layer or len(ids) != 16 for l, ids, _ in visits):
                            raise ValueError("Invalid temporal pair")
                        grouped.append((layer, [e for _, ids, _ in visits for e in ids], None))
            def measure(visits):
                arm = replay(dict(stage, visits=visits), seeds[gpu])
                arm["operands"] = sum(len(set(ids))*resident_bytes(l) for l, ids, _ in visits)
                return arm
            arms.append(dict(separate=measure(separate), grouped=measure(grouped)))
        results.append(dict(depth=depth, turns=pairs*len(turns), devices=arms))
    return results


def rotation_demand(trace, run, steps, quanta):
    """Hold pair membership and stage split fixed. Screen ordering and score resets."""
    stages = trace["gpus"]
    pairs, halves, seeds = pair_inputs(trace, run, steps)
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


def handoff(stage, local, seeds, peer, width):
    """Test starting placement separately from ongoing admission and charge transfers."""
    start = [tuple(k) for k in stage["start"]]
    owned = set(start)
    shared = owned | {tuple(k) for k in peer}
    first = {}
    for layer, picks, _ in stage["visits"]:
        for e in picks:
            key = layer, e
            first.setdefault(key, len(first))

    def fill(order):
        free = stage["payload"]
        keys = []
        for key in order:
            if weight(key) <= free:
                keys.append(key)
                free -= weight(key)
        # Least preferred first in the victim lists.
        return keys[::-1]

    ranked = sorted(local, key=lambda k: (-local[k], k not in owned, k))
    # Preserve even locally owned banks with zero prompt selections.
    keep = [k for k in start if k[0]//24 == stage["visits"][0][0]//24]
    replace = fill(keep + [k for k in ranked if k not in owned])
    # Keep existing ties in their recorded order. New keys are oldest.
    replace = [k for k in replace if k not in owned] + keep
    choices = dict(recorded=start, replace=replace, peer=fill(k for k in ranked if k in shared),
                   prompt=fill(ranked), future=fill(first))
    result = {}
    for name, keys in choices.items():
        new = set(keys) - owned
        arm = dict(stage, start=keys, payload=sum(map(weight, keys)))
        prefixes = {}
        # Count aggregate pair dispatches, without assuming round-robin scheduling.
        for n in sorted({width//2, 8*width//2, len(stage["visits"])//24}):
            if n*24 <= len(stage["visits"]):
                prefixes[2*n] = replay(dict(arm, visits=stage["visits"][:24*n]), seeds)["upload"]
        result[name] = dict(retained=arm["payload"], peer_bytes=sum(map(weight, new & shared)),
                            host_bytes=sum(map(weight, new - shared)), uploads=prefixes)
    return result


def analyze(trace, run, prompts, outputs, *, grouping=False, counts=False, placement=False, cuts=(), capacities=(None, None)):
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
                if capacity is not None:
                    # Grant unused headroom as empty slots, never as free expert hits.
                    stats["frequency_at_cap"] = replay(dict(stage, final=capacity), seeds)
                stats["rolling"] = replay(stage, seeds, rolling=True)
                if placement:
                    stats["handoff"] = handoff(stage, local, seeds, trace["gpus"][1-gpu]["start"], len(lanes))
                if counts:
                    stats["ahead"] = {n: replay(stage, seeds, rolling=True, ahead=n)["upload"]
                                      for n in (1, 2, 4, 8)}
            if grouping and scale == len(lanes):
                if len(run["stage_spans"])*2 != len(lanes):
                    raise ValueError("Missing paired ownership")
                stats["grouped"] = grouped_demand(stage, run["stage_spans"], gpu, seeds)
        if counts:
            prior = {k: 32 * n / (total // 8) for k, n in local.items()}
            stats["popularity"] = {
                "forecast32": popularity(stage, prior, mode="forecast", horizon=32),
                "forecast128": popularity(stage, prior, mode="forecast"),
                "total": popularity(stage, {}, mode="total"),
                "remaining": popularity(stage, {}, mode="remaining"),
            }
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
    parser.add_argument("--placement", action="store_true", help="Price initial placement by prompt rank")
    parser.add_argument("--counts", action="store_true", help="Compare causal and oracle popularity")
    parser.add_argument("--grouping", action="store_true", help="Compare joint layer demand at mean seed")
    parser.add_argument("--cuts", nargs="+", type=int, help="Layer splits to replay at fixed expert capacity")
    parser.add_argument("--temporal", nargs="+", type=int, help="Perfect draft depths including current row")
    parser.add_argument("--quanta", nargs="+", type=int, help="Pair dispatch windows in transitions")
    parser.add_argument("--pool", action="store_true", help="Replay a shared cache with free peer reads")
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
                         cuts=args.cuts, counts=args.counts, placement=args.placement, capacities=limits)
        if args.pool:
            report["pool"] = pooled_demand(trace, run, panel["generate"] - 1)
        if args.temporal:
            report["temporal"] = temporal_demand(trace, run, panel["generate"] - 1, args.temporal)
        if args.quanta:
            report["rotations"] = rotation_demand(trace, run, panel["generate"] - 1, args.quanta)
        print(json.dumps(report), flush=True)
