#!/usr/bin/env python3
"""Replay bounded host pin choices against fixed striped Small decode misses."""
import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_link import summarize
from analyze_small_pair_uploads import fill_causes
from inkling2_small_blocks import resident_bytes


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="Directory with exported masks and matching N.out files")
    mode.add_argument("--export", type=Path, help="Existing directory for new --mixed schedules")
    args = parser.parse_args()
    for row in analyze(args.directory, args.pin_mib << 20, export=args.export, replay=args.replay):
        print(json.dumps(row))
