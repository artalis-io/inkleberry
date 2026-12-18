#!/usr/bin/env python3
"""Check a causal suffix run against its complete scalar rotation before reporting rates."""
import argparse
import json
import math
from pathlib import Path
import statistics

from analyze_small_suffix import PIN, consensus_predictions, predictions
from benchmark_small_campaign import solo_rotation, turnover_identity


def verify_events(prompt, tokens, events, times, *, adaptive=False, consensus=False):
    guesses = list(consensus_predictions(prompt, tokens) if consensus else predictions(prompt, tokens, 4, 8192))
    observed = []
    pos = 0
    for (guess, advance), seconds in zip(events, times, strict=True):
        if (type(guess) is not int or type(advance) is not int or pos >= len(guesses)
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid event")
        expected = guesses[pos] if pos + 2 <= len(guesses) else None
        if adaptive and (len(observed) < 16 or sum(observed[-16:]) < 14):
            expected = None
        if guess != (-1 if expected is None else expected) or advance != 1 + (expected == tokens[pos+1]):
            raise ValueError(f"Incorrect target proposal or commit at transition {pos}")
        observed.extend(guesses[i] == tokens[i+1] for i in range(pos, pos+advance)
                        if guesses[i] is not None)
        pos += advance
    if pos != len(guesses):
        raise ValueError("Incomplete target")


def metrics(rows, field):
    """Report actual gaps between publications, including two-token bursts."""
    gaps = sorted(t for row in rows for t in row[field])
    useful = sum(len(row["tokens"]) - 1 for row in rows)
    energies = [row.get("decode_board_mj") for row in rows]
    if any(v is not None for v in energies):
        if any(not isinstance(v, list) or len(v) != 2 or any(type(e) is not int or e <= 0 for e in v)
               for v in energies):
            raise ValueError("Incomplete decode energy counters")
        joules = sum(map(sum, energies)) / 1000 / useful
    else:
        joules = None
    stages = [stage for row in rows for stage in row["decode_expert_tiers"]]
    if (any([tier["gpu"] for tier in row["decode_expert_tiers"]] != [0, 1]
            or row["decode_swap_bytes"] != [0, 0] for row in rows)
            or any(type(t["expert_upload_bytes"]) is not int or t["expert_upload_bytes"] < 0 for t in stages)):
        raise ValueError("Invalid decode tiers or process swap")
    return dict(emission_ms=[1000*gaps[math.ceil(q*len(gaps))-1] for q in (.50, .95, .99)],
                board_j_per_token=joules,
                expert_gib=sum(t["expert_upload_bytes"] for t in stages) / 2**30,
                storage_bytes=sum(r["decode_ram"]["process_storage_read_bytes"] for r in rows))


def matched_costs(controls, runs):
    """Wall differences at aligned token positions include cache and system effects."""
    seconds = dict(hit=0., reject=0., scalar=0.)
    oracle = 0.
    for x, y in zip(controls, runs, strict=True):
        pos = 0
        for (guess, advance), dt in zip(y["suffix_events"], y["step_seconds"], strict=True):
            kind = "scalar" if guess < 0 else "hit" if advance == 2 else "reject"
            scalar = sum(x["decode_seconds"][pos:pos+advance])
            seconds[kind] += scalar - dt
            # Hindsight on fixed boundaries cannot model the resulting cache state.
            oracle += scalar if guess < 0 else min(dt, scalar)
            pos += advance
        if pos != len(x["decode_seconds"]):
            raise ValueError("Incomplete matched intervals")
    return seconds, oracle


def compare(reference, candidate):
    solo_rotation([reference])
    base, trial = [json.loads(p.read_text()) for p in (reference, candidate)]
    turnover_identity(trial)
    policy = trial.pop("continuation")
    if (base.pop("continuation") != "scalar-stripe-v1" or policy not in (
            "suffix4-stripe-v1", "suffix4-14of16-v1", "suffix2-16-consensus-v1")
            or any(base[k] != PIN[k] for k in ("checkpoint", "revision", "sha256"))):
        raise ValueError("Expected pinned scalar and suffix reports")
    controls, runs = base.pop("runs"), trial.pop("runs")
    if base != trial or len(controls) != 7:
        raise ValueError("Unmatched rotation")
    rows = []
    for i, (prompt, x, y) in enumerate(zip(base["prompts"], controls, runs, strict=True)):
        for key in ("tokens", "tc_picks", "prefill_logits_sha256", "logits_sha256"):
            if x[key] != y[key]:
                raise ValueError(f"Request {i} differs at {key}")
        events, times = y["suffix_events"], y["step_seconds"]
        tokens = y["tokens"]
        if len(tokens) != base["generate"]:
            raise ValueError("Short generation")
        verify_events(prompt, tokens, events, times, adaptive=policy == "suffix4-14of16-v1",
                      consensus=policy == "suffix2-16-consensus-v1")
        checks = [t for (g, _), t in zip(events, times) if g >= 0]
        rows.append(dict(transitions=len(tokens)-1, checks=len(checks),
                         accepted=len(tokens)-1-len(events), pair_s=sum(checks),
                         scalar_s=sum(x["decode_seconds"]), trial_s=sum(times),
                         trial_tps=(len(tokens)-1)/sum(times)))
    totals = {k: sum(row[k] for row in rows[1:]) for k in rows[0] if k != "trial_tps"}
    savings, oracle = matched_costs(controls[1:], runs[1:])
    return dict(policy=policy, rows=rows, fresh=dict(**totals,
                control=metrics(controls[1:], "decode_seconds"),
                candidate=metrics(runs[1:], "step_seconds"),
                matched_savings_s=savings, fixed_schedule_hindsight_tps=totals["transitions"]/oracle,
                scalar_tps=totals["transitions"]/totals["scalar_s"],
                trial_tps=totals["transitions"]/totals["trial_s"],
                median_request_tps=statistics.median(row["trial_tps"] for row in rows[1:]),
                mean_check_ms=1000*totals["pair_s"]/totals["checks"] if totals["checks"] else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
