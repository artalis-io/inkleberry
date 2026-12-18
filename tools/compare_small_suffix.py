#!/usr/bin/env python3
"""Check a causal suffix run against its complete scalar rotation before reporting rates."""
import argparse
import json
import math
from pathlib import Path
import statistics

from analyze_small_suffix import PIN, predictions, solo_rotation


def verify_events(prompt, tokens, events, times):
    guesses = list(predictions(prompt, tokens, 4, 8192))
    pos = 0
    for (guess, advance), seconds in zip(events, times, strict=True):
        if (type(guess) is not int or type(advance) is not int or pos >= len(guesses)
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid event")
        expected = guesses[pos] if pos + 2 <= len(guesses) else None
        if guess != (-1 if expected is None else expected) or advance != 1 + (expected == tokens[pos+1]):
            raise ValueError(f"Incorrect target proposal or commit at transition {pos}")
        pos += advance
    if pos != len(guesses):
        raise ValueError("Incomplete target")


def compare(reference, candidate):
    solo_rotation([reference])
    base, trial = [json.loads(p.read_text()) for p in (reference, candidate)]
    if (base.pop("continuation") != "scalar-stripe-v1" or trial.pop("continuation") != "suffix4-stripe-v1"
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
        verify_events(prompt, tokens, events, times)
        checks = [t for (g, _), t in zip(events, times) if g >= 0]
        rows.append(dict(transitions=len(tokens)-1, checks=len(checks),
                         accepted=len(tokens)-1-len(events), pair_s=sum(checks),
                         scalar_s=sum(x["decode_seconds"]), trial_s=sum(times),
                         trial_tps=(len(tokens)-1)/sum(times)))
    totals = {k: sum(row[k] for row in rows[1:]) for k in rows[0] if k != "trial_tps"}
    return dict(rows=rows, fresh=dict(**totals,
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
