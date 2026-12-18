#!/usr/bin/env python3
"""Replay bounded host pin choices against striped or stage-local Small misses."""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path

from analyze_small_link import summarize
from analyze_small_pair_uploads import fill_causes
from inkling2_small_blocks import resident_bytes
from replay_small_stages import account


def select(scores, budget):
    """Maximize covered score per bank access, weighted by exact bank bytes."""
    if budget < 0:
        raise ValueError("Negative pin budget")
    ranked = [[], []]
    sizes = [resident_bytes(0), resident_bytes(40)]
    for key, score in scores.items():
        if score > 0:
            ranked[key[0] >= 40].append(key)
    prefix = []
    for group, n in zip(ranked, sizes, strict=True):
        group.sort(key=lambda k: (-scores[k], k))
        sums = [0]
        for k in group:
            sums.append(sums[-1] + n * scores[k])
        prefix.append(sums)
    best = (-1, 0, 0)
    for mx in range(min(len(ranked[1]), budget // sizes[1]) + 1):
        nv = min(len(ranked[0]), (budget - mx * sizes[1]) // sizes[0])
        best = max(best, (prefix[0][nv] + prefix[1][mx], nv, mx))
    return set(ranked[0][:best[1]] + ranked[1][:best[2]])


def coverage(trace, budget, previous):
    initial = {tuple(k) for stripe in trace["initial"] for k in stripe}
    prompt = {(l, int(e)): n for l, row in enumerate(trace["demand"]) for e, n in row.items()}
    cold = {k: v for k, v in prompt.items() if k not in initial}
    actual = Counter()
    dual = []
    for left, right in trace["decode_fills"]:
        group = [tuple(k) for k in left + right]
        actual.update(group)
        if left and right:
            dual.append(group)
    sizes = {k: resident_bytes(k[0]) for k in actual}
    total = sum(sizes[k] * n for k, n in actual.items())
    result = dict(total=total, dual=len(dual))
    for label, scores in (("prompt", prompt), ("nonresident", cold), ("oracle", actual)):
        chosen = select(scores, budget)
        # Only the previous request's nonresident set can carry over.
        if label == "nonresident":
            result["new_bytes"] = sum(resident_bytes(l) for l, _ in chosen - previous)
            result["previous_covered"] = sum(sizes[k] * n for k, n in actual.items() if k in previous)
            successor = chosen
        result[label] = dict(pinned=sum(resident_bytes(l) for l, _ in chosen),
                             covered=sum(sizes[k] * n for k, n in actual.items() if k in chosen),
                             both=sum(chosen.issuperset(group) for group in dual))
    return result, successor


def schedule(trace, chosen):
    """Bit j selects the jth recorded upload on the corresponding device."""
    for i, pair in enumerate(trace["decode_fills"]):
        if any(pair):
            masks = [sum(1 << j for j, key in enumerate(keys) if tuple(key) in chosen) for keys in pair]
            yield (*divmod(i, 48), *map(len, pair), *masks)


def second_owner_pins(warmup, budget):
    """Freeze a GPU 1 set from paired warm-up misses before observing later cohorts."""
    counts = Counter((layer, e) for layer, _, missing in warmup["gpus"][1]["visits"] for e in missing)
    return frozenset(select(counts, budget))


def owner_masks(trace, tiers, transitions, budget, prompt_tokens, capacities=(None, None), *, paired=False,
                frozen=None):
    """Stage-local owners. Preserve exact per-device upload order."""
    if len(trace["gpus"]) != 2 or len(tiers) != 2 or len(trace["demand"]) != 48 or transitions <= 0:
        raise ValueError("Invalid stage geometry")
    cold, actual, ordered, stats = {}, Counter(), [], []
    for gpu, (stage, tier) in enumerate(zip(trace["gpus"], tiers)):
        start = set(map(tuple, stage["start"]))
        stats.append(account(stage, gpu, tier, transitions, rows=2 if paired else 1, capacity=capacities[gpu]))
        for l in range(24 * gpu, 24 * (gpu + 1)):
            row = trace["demand"][l]
            if (not row or sum(row.values()) != prompt_tokens * 8 or
                    any(type(n) is not int or n <= 0 or str(int(e)) != e or not 0 <= int(e) < 384
                        for e, n in row.items())):
                raise ValueError("Invalid prompt demand")
            cold.update({(l, int(e)): n for e, n in row.items() if (l, int(e)) not in start})
        # Paired traces record unique absent IDs in first-pick order
        # before the owner sweeps both rows. A shared miss loads once.
        fills = []
        for l, picks, missing in stage["visits"]:
            ordered_ids = [e for e in dict.fromkeys(picks) if e in missing]
            if paired and ordered_ids != missing:
                raise ValueError("Unexpected pair miss order")
            fills.extend((l, e) for e in ordered_ids)
        if not paired or "uploads" in stage:
            if "uploads" not in stage or fills != list(map(tuple, stage["uploads"])):
                raise ValueError("Upload records disagree")
        if tier["staged_upload_bytes"] != stats[-1]["uploaded"]:
            raise ValueError("Upload records disagree")
        actual.update(fills)
        ordered.extend(fills)
    if frozen is None:
        chosen = select(cold, budget)
        other = select(actual, budget)
    else:
        # Only cohort zero can populate the fixed set. Pin pressure is
        # asymmetric because the second owner also serves all MXFP8 banks.
        chosen = select({k: n for k, n in cold.items() if k[0] >= 24}, budget)
        if (not paired or any(not 24 <= l < 48 or not 0 <= e < 384 for l, e in frozen)
                or sum(resident_bytes(l) for l, _ in frozen) > budget):
            raise ValueError("Invalid GPU 1 warm-up set")
        other = frozen
    return [(k[0], int(k in chosen) + 2 * (k in other)) for k in ordered], chosen, stats


def retained_masks(trace, rows, pools, budget):
    """Charge the first staging copy. Keep only complete banks, LRU per owner."""
    result = []
    for g, stage in enumerate(trace["gpus"]):
        pool = pools[g]
        free = budget // 2 - sum(pool.values())
        for l, e in stage["uploads"]:
            key = l, e
            if len(result) >= len(rows):
                raise ValueError("Missing owner masks")
            layer, mask = rows[len(result)]
            if layer != l or l//24 != g:
                raise ValueError("Unexpected owner order")
            hit = key in pool
            result.append((l, (mask & 1) + 2 * hit))
            if hit:
                pool.move_to_end(key)
            elif resident_bytes(l) <= budget // 2:
                while free < resident_bytes(l):
                    free += pool.popitem(last=False)[1]
                pool[key] = resident_bytes(l)
                free -= pool[key]
    if len(result) != len(rows):
        raise ValueError("Missing owner uploads")
    return result


def owner_times(lines):
    """Time both owners once per round, including any skew at submission."""
    starts = {}
    ends = {}
    for line in lines:
        r, arm, gpu, start, end = map(int, line.split())
        key = r, arm, gpu
        if key in starts or not (0 <= r < 4 and 0 <= arm < 3 and gpu in (0, 1) and 0 <= start < end):
            raise ValueError("Invalid owner timing")
        starts[key], ends[key] = start, end
    if len(starts) != 24:
        raise ValueError("Incomplete owner timings")
    last = 0
    durations = [[], [], []]
    for r in range(4):
        for arm in (range(3) if r % 2 == 0 else (2, 1, 0)):
            begin = min(starts[r, arm, d] for d in (0, 1))
            end = max(ends[r, arm, d] for d in (0, 1))
            if begin < last:
                raise ValueError("Owner rounds overlap or out of order")
            durations[arm].append((end - begin) / 1e9)
            last = end
    return durations


def owners(directory, budget, export, replay, retain, *, paired=False, second_owner=False):
    frozen = None
    pools = [OrderedDict(), OrderedDict()]
    panel = json.loads((directory / "protected/pair8192/interleaved.json").read_text())
    if len(panel["runs"]) < 2:
        raise ValueError("Expected warm-up and timed runs")
    width = len(panel["runs"][0]["lanes"])
    if (panel["tc_interleave"] != ("stage-pairs" if paired else "scalar")
            or width not in ((4, 8) if paired else (2,)) or (paired and retain)
            or len(panel["prompts"]) != width * len(panel["runs"])
            or panel["layer_cut"] != 24 or not panel["decode_stage"]
            or panel["expert_pinned_mib"] or not 2 <= panel["generate"] <= 513):
        raise ValueError("Expected unpinned stage owners")
    transitions = width * (panel["generate"] - 1)
    previous = set()
    for i, run in enumerate(panel["runs"]):
        if (len(run["lanes"]) != width or run["swap_bytes"] != [0, 0, 0]
                or any(len(l["tokens"]) != panel["generate"] for l in run["lanes"])):
            raise ValueError("Invalid stage pair")
        if paired:
            from inkling2_small_tc_pair import stage_ownership
            stage_ownership(run, width, paired=True)
            if (run["paired_steps"] != transitions // 2 or run["cache_trial"] not in
                    ("stage-local-sqrt7-match32", "stage-local-sqrt7-match32-mean")):
                raise ValueError("Invalid paired ownership")
        elif (run["stage_trial"] != "two-stage-handoff-v1" or run["paired_steps"]
              or run["cache_trial"] != "stage-local-sqrt7-match32"):
            raise ValueError("Invalid scalar ownership")
        trace = json.loads((directory / f"routes{i}.json").read_text())
        limits = tuple(panel["cache"][k] << 20 for k in ("expert_vram_mib", "second_vram_mib"))
        prompts = panel["prompts"][width*i:width*(i+1)]
        if second_owner and i == 0:
            frozen = second_owner_pins(trace, budget)
        rows, chosen, stats = owner_masks(trace, run["decode_expert_tiers"], transitions, budget,
                                          sum(map(len, prompts)), limits, paired=paired, frozen=frozen)
        if retain:
            rows = retained_masks(trace, rows, pools, budget)
        if export:
            with (export / f"{i}.txt").open("x") as f:
                for row in rows:
                    print(*row, file=f)
        devices = [[sum(resident_bytes(l) for l, mask in rows if l//24 == g and (not bit or mask & bit))
                    for bit in (0, 1, 2)] for g in range(2)]
        result = dict(run=i, second="lru" if retain else "oracle",
                      new_bytes=sum(resident_bytes(l) for l, _ in chosen - previous),
                      devices=devices, stages=stats)
        if second_owner:
            result.update(second="warmup", warmup_bytes=sum(resident_bytes(l) for l, _ in frozen))
        if replay and i:
            if [tuple(map(int, line.split())) for line in (replay / f"{i}.txt").read_text().splitlines()] != rows:
                raise ValueError("Changed owner schedule")
            result["seconds"] = owner_times((replay / f"{i}.out").read_text().splitlines())
        yield result
        previous = chosen


def analyze(directory, budget, *, export=None, replay=None):
    report = json.loads((directory / "generation.json").read_text())
    if (report["continuation"] != "scalar-stripe-v1" or not report["prompt_turnover"]
            or report["expert_pinned_mib"] or len(report["runs"]) != len(report["prompts"])):
        raise ValueError("Expected unpinned striped turnover")
    previous = set()
    for i, run in enumerate(report["runs"]):
        steps = len(run["tokens"]) - 1
        trace = json.loads((directory / f"continuation-{i}.json").read_text())
        if (steps < 1 or len(trace["demand"]) != 48 or
                any(sum(row.values()) != 8 * len(report["prompts"][i]) for row in trace["demand"])):
            raise ValueError("Mismatched prompt demand")
        tiers = run["decode_expert_tiers"]
        fill_causes(trace, steps, tiers, solo=True)
        result, previous = coverage(trace, budget, previous)
        if result["total"] != sum(t["expert_upload_bytes"] for t in tiers):
            raise ValueError("Pin replay bytes differ")
        if export is not None:
            with (export / f"{i}.txt").open("x") as f:
                for visit in schedule(trace, previous):
                    print(*visit, file=f)
        if replay and (replay / f"{i}.out").exists():
            visits = list(schedule(trace, previous))
            with (replay / f"{i}.txt").open() as f:
                if [tuple(map(int, line.split())) for line in f] != visits:
                    raise ValueError("Unexpected pin mask or miss order")
            with (replay / f"{i}.out").open() as f:
                result["replay"] = list(summarize([v[:4] for v in visits], [None] * steps, f, mixed=True))
        yield dict(run=i, steps=steps, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pin-mib", type=int, default=61420)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--paired-owners", action="store_true", help="Export B=4/8 stage-pair uploads")
    stages.add_argument("--owners", action="store_true", help="Export scalar B=2 stage uploads")
    parser.add_argument("--retain", action="store_true", help="Replace the owner oracle with staged LRU reuse")
    parser.add_argument("--second-owner", action="store_true",
                        help="Compare GPU 1 prompt pins against fixed warm-up misses on that GPU")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="Directory with exported masks and matching N.out files")
    mode.add_argument("--export", type=Path, help="Existing directory for new link schedules")
    args = parser.parse_args()
    if args.retain and not args.owners:
        parser.error("--retain requires --owners")
    if args.second_owner and not args.paired_owners:
        parser.error("--second-owner requires --paired-owners")
    results = (owners(args.directory, args.pin_mib << 20, args.export, args.replay, args.retain,
                      paired=args.paired_owners, second_owner=args.second_owner)
               if args.owners or args.paired_owners else
               analyze(args.directory, args.pin_mib << 20, export=args.export, replay=args.replay))
    for row in results:
        print(json.dumps(row))
