"""Check native four-position lookup against the scalar oracle and measured pair."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from analyze_small_consensus_width import draft
from analyze_small_suffix import consensus_predictions
from benchmark_small_campaign import turnover_identity
from compare_small_suffix import compare, metrics


def validate(prompt, run, *, auto_width=False, cost_width=False):
    if cost_width:
        from inkling2_small_suffix_cost import SuffixCost
        cost = SuffixCost()
        if (len(run["cost_uploads"]) != len(run["cost_seconds"]) or
                len(run["cost_seconds"]) != len(run["suffix_events"]) or
                sum(run["cost_uploads"]) != sum(t["expert_upload_bytes"] for t in run["decode_expert_tiers"])):
            raise ValueError("Inconsistent cost observations")
    tokens = run["tokens"]
    prior = list(consensus_predictions(prompt, tokens)) if auto_width else []
    hits = []
    pos = 0
    totals = Counter()
    for step, ((proposals, advance), dt) in enumerate(zip(run["suffix_events"], run["step_seconds"], strict=True)):
        remaining = len(tokens) - 1 - pos
        if (remaining <= 0 or type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0
                or type(advance) is not int or any(type(t) is not int for t in proposals)):
            raise ValueError("Invalid event")
        expected = list(draft(prompt[-8192:]+tokens[:pos+1], 4)) if remaining >= 2 else []
        wide = not auto_width or (len(hits) >= 16 and sum(hits[-16:]) >= 15)
        if not wide or remaining < 4 or len(expected) < 3:
            expected = expected[:1]
        if cost_width:
            offered = expected
            expected = offered[:cost.choose(offered)-1]
            if offered and not expected:
                totals["declined"] += 1
        useful = 1
        for offset, token in enumerate(expected, 1):
            if tokens[pos+offset] != token:
                break
            useful += 1
        if proposals != expected or advance != useful:
            raise ValueError(f"Incorrect proposal or commit at transition {pos}")
        width = 1 + len(expected)
        totals[f"calls{width}"] += 1
        totals[f"seconds{width}"] += dt
        totals[f"width{width}_advance{advance}"] += 1
        if cost_width:
            duration = run["cost_seconds"][step]
            uploaded = run["cost_uploads"][step]
            if (type(uploaded) is not int or uploaded < 0 or
                    type(duration) not in (int, float) or not 0 < duration <= dt):
                raise ValueError("Invalid cost observation")
            cost.observe(offered, width, tokens[pos+1:pos+useful+1], duration, uploaded)
        if auto_width:
            hits.extend(prior[i] == tokens[i+1] for i in range(pos, pos+useful) if prior[i] is not None)
        pos += useful
    if pos != len(tokens)-1:
        raise ValueError("Incomplete continuation")
    return totals


def aligned_costs(pairs, trials):
    """Compare equal committed intervals, including work spent on wrong guesses."""
    groups = {}
    for pair, trial in zip(pairs, trials, strict=True):
        steps = iter(zip(pair["suffix_events"], pair["step_seconds"], strict=True))
        for (ids, advance), dt in zip(trial["suffix_events"], trial["step_seconds"], strict=True):
            remaining = advance
            cost = 0.
            while remaining > 0:
                item = next(steps, None)
                if item is None:
                    raise ValueError("Missing pair interval")
                (_, n), seconds = item
                if n not in (1, 2) or n > remaining:
                    raise ValueError("Misaligned pair interval")
                remaining -= n
                cost += seconds
            key = f"width{1+len(ids)}_advance{advance}"
            groups.setdefault(key, Counter()).update(calls=1, pair_s=cost, trial_s=dt)
        if next(steps, None) is not None:
            raise ValueError("Unused pair interval")
    return groups


def analyze(reference, pair, trial):
    control = compare(reference, pair)
    if control["policy"] != "suffix2-16-consensus-v1":
        raise ValueError("Expected consensus control")
    candidate = json.loads(trial.read_text())
    baseline = json.loads(pair.read_text())
    a, left = turnover_identity(baseline)
    b, right = turnover_identity(candidate)
    a.pop("continuation")
    policy = b.pop("continuation")
    auto = policy == "suffix2-16-width15of16-v1"
    cost = policy == "suffix2-16-cost-v1"
    if (not auto and not cost and policy != "suffix2-16-quad-v1") or a != b or left != right:
        raise ValueError("Mismatched configuration, output, logit digest or prompt picks")
    rows = [validate(p, r, auto_width=auto, cost_width=cost)
            for p, r in zip(candidate["prompts"], candidate["runs"], strict=True)]
    totals = Counter()
    for row in rows[1:]:
        totals.update(row)
    if not auto and not cost and not totals["calls4"]:
        raise ValueError("No four-row checks")
    runs = candidate["runs"][1:]
    elapsed = sum(sum(x["step_seconds"]) for x in runs)
    return dict(policy=policy, control=control["fresh"], counts=totals,
                quad_ms=1000*totals["seconds4"]/totals["calls4"] if totals["calls4"] else None,
                aligned=None if cost else aligned_costs(baseline["runs"][1:], runs),
                tps=control["fresh"]["transitions"]/elapsed, warm=metrics(runs, "step_seconds"),
                prefill=sum(map(len, candidate["prompts"][1:]))/sum(x["prefill_seconds"] for x in runs),
                request_tps=[(len(x["tokens"])-1)/sum(x["step_seconds"]) for x in candidate["runs"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "pair", "trial"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.reference, args.pair, args.trial), indent=2, allow_nan=False))
