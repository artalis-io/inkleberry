#!/usr/bin/env python3
"""Replay measured scalar or independent paired routes against prefill's two expert stripes."""
import argparse
from collections import Counter, OrderedDict
import json
from math import isqrt
from pathlib import Path

from analyze_small_routes import Cache
from bound_small_turnover import floor
from inkling2_small_blocks import resident_bytes
from replay_small_stages import replay as replay_frequency


class StripeCache(Cache):
    """Model the protected selection and optional byte-bounded hit segment."""

    def __init__(self):
        super().__init__(0, resident_bytes)
        self.hot = OrderedDict()
        self.hot_bytes = self.limit = 0

    def select(self, key, held):
        if key in self.hot:
            self.hot.move_to_end(key)
        elif key in self.entries:
            if not self.limit:
                self.entries.move_to_end(key)
                return
            size = self.entries.pop(key)
            self.hot[key] = size
            self.hot_bytes += size
            while self.hot_bytes > self.limit:
                older, n = self.hot.popitem(last=False)
                self.entries[older] = n
                self.hot_bytes -= n
        else:
            size = self.payload(key[0])
            while self.bytes + size > self.budget:
                victim = next((k for q in (self.entries, self.hot) for k in q if k not in held), None)
                if victim is None:
                    raise ValueError("Selected stripe exceeds replay budget")
                if victim in self.hot:
                    n = self.hot.pop(victim)
                    self.hot_bytes -= n
                else:
                    n = self.entries.pop(victim)
                self.bytes -= n
            self.miss_bytes += size
            self.bytes += size
            self.entries[key] = size


def replay(trace, steps, actual, *, mode="stripe", cut=24, budgets=None):
    """Replay LRU from measured entries at their initial size or explicit byte capacities."""
    initial, routes = trace["initial"], trace["routes"]
    width = trace.get("width", 1)
    if type(width) is not int or width not in (1, 2):
        raise ValueError("Invalid continuation width")
    if len(initial) != 2 or not steps or len(routes) != steps * 48:
        raise ValueError("Incomplete Small continuation")
    striped = trace.get("striped", False)
    ranked = mode in ("demand", "cost", "protected")
    if striped:
        if "width" not in trace or mode not in ("stripe", "demand", "cost", "protected"):
            raise ValueError("Expected explicit striped replay width and stripe policy")
        pinned = set(map(tuple, trace["pinned"]))
        prompt_counts = [{int(k): v for k, v in counts.items()} for counts in trace["demand"]]
        if len(prompt_counts) != 48 or any(not row or any(not 0 <= e < 384 or type(n) is not int or n <= 0
                                                 for e, n in row.items()) for row in prompt_counts):
            raise ValueError("Invalid stripe demand")
    else:
        pinned = set()
    if not striped and mode not in ("stripe", "peer-hits", "local"):
        raise ValueError("Invalid placement")
    if type(cut) is not int or not 1 <= cut < 48 or (cut != 24 and mode != "local"):
        raise ValueError("Alternative layer cuts require a local two-device replay")
    if budgets is not None and (len(budgets) != 2 or any(type(n) is not int or n <= 0 for n in budgets)):
        raise ValueError("Invalid byte capacities")
    initial_bytes = []
    caches = []
    seen = []
    for gpu, entries in enumerate(initial):
        if not entries:
            raise ValueError("Empty initial cache")
        cache = StripeCache() if striped else Cache(0, resident_bytes)
        for layer, expert in entries:
            if not (0 <= layer < 48 and 0 <= expert < 384) or (layer, expert) in cache.entries:
                raise ValueError("Invalid initial cache")
            cache.budget += resident_bytes(layer)
            cache.access((layer, expert))
        initial_bytes.append(cache.budget)
        if budgets is not None:
            if budgets[gpu] < cache.budget:
                raise ValueError("Replay budget smaller than initial payload")
            cache.budget = budgets[gpu]
        if striped and any(k[1] % 2 != gpu for k in cache.entries):
            raise ValueError("Misplaced striped expert")
        if mode == "protected":
            cache.limit = cache.bytes * 9 // 10
        if ranked:
            # One stable ordering at the prompt boundary.
            def score(k):
                return prompt_counts[k[0]].get(k[1], 0) * (1 if mode == "cost" and k in pinned else 2)
            for key in sorted(cache.entries, key=score):
                cache.entries.move_to_end(key)
        elif mode != "stripe":
            # Match prefer_decode_layers without losing order within a half.
            for key in list(cache.entries):
                if int(key[0] >= cut) == gpu:
                    cache.entries.move_to_end(key)
        cache.miss_bytes = 0
        caches.append(cache)
        seen.append(set(cache.entries))
    pinned_misses = 0
    if len(actual) != 2 or any(type(n) is not int or n < 0 for n in actual):
        raise ValueError("Invalid measured upload totals")
    striped_bytes = 0
    measured = [0, 0]
    remote_layers = remote_rows = 0
    dual_uploads = uploading = union_bytes = selected_bytes = 0
    compulsory = critical = split = scalar = callback = upload_callback = 0
    for index, (layer, ids, uploaded, elapsed, fallback) in enumerate(routes):
        rows = [ids[i:i+8] for i in range(0, len(ids), 8)]
        if (layer != index % 48 or len(ids) != 8 * width
                or any(row != sorted(set(row)) or not 0 <= row[0] <= row[-1] < 384 for row in rows)
                or elapsed <= 0 or uploaded < 0 or ((width == 2 or striped) and fallback)
                or fallback not in (0, 8) or uploaded % resident_bytes(layer)):
            raise ValueError("Invalid Small route")
        # Every input trace was recorded at 24/24 regardless of the modeled cut.
        if striped:
            if uploaded > len(set(ids)) * resident_bytes(layer):
                raise ValueError("Excess striped upload")
            striped_bytes += uploaded
        else:
            measured[int(layer >= 24)] += uploaded
        scalar += fallback // 8
        callback += elapsed
        if uploaded:
            upload_callback += elapsed
        selected_bytes += len(ids) * resident_bytes(layer)
        union_bytes += len(set(ids)) * resident_bytes(layer)
        before = [cache.miss_bytes for cache in caches]
        split += len({i & 1 for i in ids}) == 2
        owner = int(layer >= cut)
        remote = 0
        held = {(layer, e) for e in ids} if striped else None
        for expert in ids:
            key = layer, expert
            gpu = expert & 1
            if mode != "stripe" and not ranked:
                # Favor local hits and fills. Only delegate peer-only hits.
                gpu = owner
                if (mode == "peer-hits" and key not in caches[owner].entries
                        and key in caches[1-owner].entries):
                    gpu = 1-owner
            remote += gpu != owner
            if key not in seen[gpu]:
                compulsory += resident_bytes(layer)
                seen[gpu].add(key)
            cache = caches[gpu]
            if striped:
                if key in pinned and key not in cache.entries and key not in cache.hot:
                    pinned_misses += resident_bytes(layer)
                cache.select(key, held)
            else:
                cache.access(key)
        remote_layers += remote > 0
        remote_rows += remote
        demand = [c.miss_bytes - b for c, b in zip(caches, before)]
        dual_uploads += all(demand)
        uploading += any(demand)
        critical += max(demand)
    if striped:
        if sum(actual) != striped_bytes:
            raise ValueError("Striped callback uploads do not reconcile with runtime")
        measured = actual
    if actual != measured:
        raise ValueError("Callback uploads do not reconcile with runtime")
    return dict(steps=steps, measured=measured, pinned_misses=pinned_misses, initial_bytes=initial_bytes, budgets=[c.budget for c in caches],
                uploads=[c.miss_bytes for c in caches], compulsory=compulsory,
                layer_max_sum=critical, mixed_parity_layers=split, scalar_layers=scalar,
                selected_bytes=selected_bytes, union_bytes=union_bytes,
                uploading_layers=uploading, dual_upload_layers=dual_uploads,
                remote_layers=remote_layers, remote_rows=remote_rows, callback_ns=callback,
                uploading_callback_ns=upload_callback)


def residency_floor(trace, steps, actual, budgets=None):
    """Fixed starting placement, byte-granular oracle. Keep joint selections atomic."""
    stats = replay(trace, steps, actual, budgets=budgets)
    result = {}
    for mode in ("local", "stripe", "initial_owner"):
        # Prepend the exact initial resident set as a compulsory first
        # group. Charging it once and subtracting it seeds the oracle.
        groups = [[dict.fromkeys(map(tuple, keys))] for keys in trace["initial"]]

        def owner(key):
            layer, expert = key
            gpu = expert % 2 if mode == "stripe" else int(layer >= 24)
            # Freeze this assignment for the whole decode, even on reload.
            if mode == "initial_owner" and key not in groups[gpu][0] and key in groups[1-gpu][0]:
                return 1 - gpu
            return gpu

        for layer, ids, *_ in trace["routes"]:
            selected = [{}, {}]
            for expert in ids:
                key = (layer, expert)
                selected[owner(key)][key] = None
            for gpu, keys in enumerate(selected):
                if keys:
                    groups[gpu].append(keys)
        devices = []
        for gpu, stream in enumerate(groups):
            initial = stats["initial_bytes"][gpu]
            capacity = stats["budgets"][gpu]
            bounds = floor(stream, capacity, lambda k: resident_bytes(k[0]))
            # Same starting slots, retire inaccessible keys first, then
            # apply online LRU in first-pick order with every active slot held.
            cache = StripeCache()
            cache.budget = capacity
            for key in sorted(stream[0], key=lambda k: owner(k) == gpu):
                cache.access(key)
            cache.miss_bytes = 0
            for group in stream[1:]:
                for key in group:
                    cache.select(key, group)
            devices.append(dict(initial=initial, capacity=capacity, lru=cache.miss_bytes,
                                compulsory=bounds["distinct"] - initial,
                                reload=bounds["empty"] - bounds["distinct"],
                                minimum=bounds["empty"] - initial))
        if mode == "stripe" and trace.get("striped") and trace.get("width") == 1:
            # Use identical initial order, held picks and byte limits. The
            # oracle alone can see future routes and evict partial experts.
            seeds = {(l, int(e)): 4 * min(7, isqrt(n) // 4)
                     for l, row in enumerate(trace["demand"]) for e, n in row.items()}
            for gpu, device in enumerate(devices):
                visits = [(l, [e for e in ids if e % 2 == gpu], None)
                          for l, ids, *_ in trace["routes"]]
                stage = dict(start=trace["initial"][gpu], payload=device["initial"],
                             final=device["capacity"], visits=visits)
                moved = replay_frequency(stage, seeds)["upload"]
                if moved < device["minimum"]:
                    raise ValueError("Frequency replay below offline transfer floor")
                device["frequency_bytes"] = moved
        result[mode] = devices
    return result


def stripes(rows):
    if len(rows) != 2:
        raise ValueError("Expected two device stripes")
    for gpu, row in enumerate(rows):
        for layer, expert in row:
            if not (0 <= layer < 48 and 0 <= expert < 384 and expert % 2 == gpu):
                raise ValueError("Invalid prompt stripe")
            yield layer, expert


def prompt_union(trace, lanes, lengths):
    """Count transfers for deferred admission of both prompts, with a fixed starting cache."""
    def payload(keys):
        return sum(resident_bytes(layer) for layer, _ in keys)

    pair = trace["prompt_lanes"]
    if len(pair) != 2 or len(trace["demand"]) != 48:
        raise ValueError("Expected two prompt lanes and all layers")
    demand, transfers = [], []
    for lane, event, length in zip(lanes, pair, lengths, strict=True):
        keys = set()
        counts = [0, 0]
        if length < 1 or len(event["demand"]) != 48:
            raise ValueError("Incomplete prompt")
        for layer, row in enumerate(event["demand"]):
            if sum(row.values()) != 8 * length:
                raise ValueError("Incomplete expert demand")
            for expert, count in row.items():
                e = int(expert)
                if not (0 <= e < 384 and str(e) == expert and 0 < count <= length):
                    raise ValueError("Invalid expert demand")
                keys.add((layer, e))
                counts[e % 2] += count
        if len(lane["prefill_expert_tiers"]) != 2:
            raise ValueError("Missing prompt device counters")
        if counts != lane["tc_picks"]:
            raise ValueError("Expert demand differs from TC dispatch")
        uploads = list(stripes(event["uploads"]))
        start = set(stripes(event["resident"]))
        if keys - start - set(uploads):
            raise ValueError("Missing prompt uploads")
        for gpu, tier in enumerate(lane["prefill_expert_tiers"]):
            if tier["gpu"] != gpu or payload(event["uploads"][gpu]) != tier["expert_upload_bytes"]:
                raise ValueError("Prompt transfer totals differ")
        demand.append(keys)
        transfers.append(uploads)
    for layer, row in enumerate(trace["demand"]):
        combined = Counter(pair[0]["demand"][layer]) + Counter(pair[1]["demand"][layer])
        if dict(combined) != row:
            raise ValueError("Combined demand mismatch")
    union = demand[0] | demand[1]
    initial = set(stripes(pair[0]["resident"]))
    compulsory = union - initial
    shared = demand[0] & demand[1]
    common_uploads = set(transfers[0]) & set(transfers[1]) & shared
    # Reserve one reusable layer per GPU before seeing either route.
    # Round up to the largest possible stripe, then discard oldest entries
    # until that many bytes have been released. No future-hit oracle.
    reserve = 192 * max(map(resident_bytes, range(48)))
    retained = set()
    for stripe in pair[0]["resident"]:
        free = 0
        for layer, expert in stripe:
            if free < reserve:
                free += resident_bytes(layer)
            else:
                retained.add((layer, expert))
    return dict(observed=payload(transfers[0] + transfers[1]), shared=payload(shared),
                reserve_per_gpu=reserve, staged=payload(union - retained),
                staged_separate=sum(payload(keys - retained) for keys in demand),
                union=payload(union), mandatory=payload(compulsory),
                repeated_shared=payload(common_uploads),
                peak_layer=[max(payload(k for k in union if k[0] == layer and k[1] % 2 == gpu)
                                for layer in range(48)) for gpu in range(2)])


def prompt_survival(trace, steps, actual):
    """Measure which unique decode keys lane two displaced or brought in."""
    if not trace.get("striped") or len(trace["prompt_lanes"]) != 2:
        raise ValueError("Expected two striped prompt lanes")

    def snapshot(rows):
        keys = set(stripes(rows))
        if len(keys) != sum(map(len, rows)):
            raise ValueError("Duplicate resident stripe entry")
        return keys

    checked = replay(trace, steps, actual, mode="protected")
    before = snapshot(trace["prompt_lanes"][1]["resident"])
    after = snapshot(trace["initial"])
    lanes = [{(layer, e) for layer, ids, *_ in trace["routes"] for e in ids[start:start+8]}
             for start in (0, 8)]
    union = lanes[0] | lanes[1]

    def size(keys):
        return sum(resident_bytes(layer) for layer, _ in keys)

    missing = size(union - after)
    if missing != checked["compulsory"] or missing > sum(actual):
        raise ValueError("Inconsistent decode upload floor")
    return dict(resident=size(after), unique=size(union), dropped=size(before - after),
                first_lost=size((before - after) & lanes[0]),
                second_gained=size((after - before) & lanes[1]),
                compulsory=missing, above_floor=sum(actual) - missing)


def selection_coverage(trace, cutoff, *, keep_pinned):
    """After prompt_union and prompt_survival checks, score demand without simulating hits."""
    if cutoff <= 0 or len(trace["prompt_lanes"]) != 2 or not trace["routes"]:
        raise ValueError("Expected positive cutoff and two nonempty histories")
    pinned = set(map(tuple, trace["pinned"]))
    hot = []
    result = []
    for i, lane in enumerate(trace["prompt_lanes"]):
        keys = {(layer, int(e)) for layer, row in enumerate(lane["demand"])
                for e, count in row.items() if count >= cutoff}
        if not keep_pinned:
            keys -= pinned
        hot.append(keys)
        picks = Counter((layer, e) for layer, ids, *_ in trace["routes"] for e in ids[8*i:8*i+8])
        result.append(dict(payload=sum(resident_bytes(l) for l, _ in keys),
                           covered=sum(picks[k] for k in keys), picks=sum(picks.values())))
    union = hot[0] | hot[1]
    return dict(cutoff=cutoff, keep_pinned=keep_pinned, lanes=result,
                union_bytes=[sum(resident_bytes(l) for l, e in union if e % 2 == g) for g in (0, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget-mib", type=int, nargs=2, metavar=("GPU0", "GPU1"),
                        help="simulate LRU growth beyond post-prompt payload to these limits")
    parser.add_argument("--residency-floor", action="store_true",
                        help="compare seeded transfer floors for layer, stripe and initial ownership")
    parser.add_argument("--prompt-union", action="store_true", help="bound joint prompt upload traffic")
    parser.add_argument("--prompt-cutoffs", type=int, nargs="+", metavar="ROWS",
                        help="report per-lane demand coverage and striped payload with --prompt-union")
    parser.add_argument("--joint", action="store_true", help="replay paired independent expert windows")
    parser.add_argument("--local-cut", type=int, choices=range(1, 48), nargs="+",
                        help="simulate local expert traffic at these layer cuts only, with fixed cache bytes")
    args = parser.parse_args()
    if args.residency_floor and (args.prompt_union or args.local_cut):
        parser.error("--residency-floor selects all ownership models without prompt replay")
    if args.prompt_cutoffs and not args.prompt_union:
        parser.error("--prompt-cutoffs requires --prompt-union")
    if args.prompt_union and not args.joint:
        parser.error("--prompt-union requires --joint")
    budgets = [n << 20 for n in args.budget_mib] if args.budget_mib else None
    directory = args.directory
    name = "interleaved.json" if args.joint else "generation.json"
    report = json.loads((directory / name).read_text())
    if args.joint and report.get("tc_interleave") not in ("joint", "stripe"):
        raise ValueError("Expected grouped independent histories")
    solo_stripe = not args.joint and report.get("continuation") == "scalar-stripe-v1"
    if (report.get("expert_placement") != "prompt-even-odd-parallel"
            or (not solo_stripe and report.get("continuation") != "scalar-layer-owner-v1")
            or report.get("layer_cut") != 24 or not report["runs"]):
        raise ValueError("Expected striped prompts and 24/24 decode")
    for i, run in enumerate(report["runs"]):
        if args.joint:
            steps = run["paired_steps"]
            duration = run["decode_seconds"]
            if len(run["lanes"]) != 2 or any(len(lane["tokens"]) != steps + 1 for lane in run["lanes"]):
                raise ValueError("Joint replay requires two full lanes")
        else:
            steps = len(run["tokens"]) - 1
            duration = sum(run["decode_seconds"])
            if len(run["decode_seconds"]) != steps:
                raise ValueError("Missing scalar intervals")
        if (not run.get("continuation_trace") or duration <= 0
                or [t["gpu"] for t in run["decode_expert_tiers"]] != [0, 1]):
            raise ValueError("Missing or inconsistent continuation evidence")
        trace = json.loads((directory / f"continuation-{i}.json").read_text())
        if trace.get("width", 1) != (2 if args.joint else 1):
            raise ValueError("Mismatched continuation width")
        if args.joint and sum(16 - len(set(row[1])) for row in trace["routes"]) != run["shared_picks"]:
            raise ValueError("Joint route overlap mismatch")
        actual = [t["expert_upload_bytes"] for t in run["decode_expert_tiers"]]
        if trace.get("striped", False) != (solo_stripe or report.get("tc_interleave") == "stripe"):
            raise ValueError("Mismatched placement")
        if args.prompt_union and not trace.get("striped"):
            raise ValueError("Expected striped pair trace")
        if trace.get("striped"):
            width = 1 if solo_stripe else 2
            prompts = report["prompts"][width*i:width*(i+1)] if report["prompt_turnover"] else report["prompts"]
            picks = 8 * sum(map(len, prompts))
            if args.local_cut or len(prompts) != width or any(sum(row.values()) != picks for row in trace["demand"]):
                raise ValueError("Invalid striped prompt totals")
        if args.residency_floor:
            print(json.dumps(dict(run=i, steps=steps, width=trace.get("width", 1),
                                  **residency_floor(trace, steps, actual, budgets))))
            continue
        if trace.get("striped"):
            if args.prompt_union:
                union = prompt_union(trace, run["lanes"], list(map(len, prompts)))
                result = dict(run=i, **union, survival=prompt_survival(trace, steps, actual))
                if args.prompt_cutoffs:
                    result["coverage"] = [selection_coverage(trace, n, keep_pinned=keep)
                                          for n in args.prompt_cutoffs for keep in (False, True)]
                print(json.dumps(result))
                continue
            for mode in ("stripe", "demand", "cost", "protected"):
                stats = replay(trace, steps, actual, mode=mode, budgets=budgets)
                print(json.dumps(dict(run=i, mode=mode, decode_seconds=duration, width=width, **stats)))
            continue
        if args.local_cut:
            for cut in args.local_cut:
                stats = replay(trace, steps, actual, mode="local", cut=cut, budgets=budgets)
                print(json.dumps(dict(run=i, mode="local", simulated_cut=cut, **stats)))
            continue
        for mode in ("local", "stripe", "peer-hits"):
            stats = replay(trace, steps, actual, mode=mode, budgets=budgets)
            print(json.dumps(dict(run=i, mode=mode, decode_seconds=duration, width=trace.get("width", 1), **stats)))


if __name__ == "__main__":
    main()
