"""Offline hindsight only. Price legal draft schedules at fixed measured width means."""
import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_consensus_width import draft
from compare_small_quad import analyze


def hindsight(prompt, tokens, prices):
    """Shortest path over committed positions with known future acceptance."""
    last = len(tokens) - 1
    distance = [0.] * (last + 1)
    choice = {}
    for i in reversed(range(last)):
        available = last - i
        guesses = list(draft(prompt[-8192:] + tokens[:i+1], min(4, available)))
        options = []
        for width, seconds in prices.items():
            if width > available or width > len(guesses) + 1:
                continue
            advance = 1
            while advance < width and guesses[advance-1] == tokens[i+advance]:
                advance += 1
            options.append((seconds + distance[i+advance], width, advance))
        distance[i], width, advance = min(options)
        choice[i] = width, advance
    calls = Counter()
    i = 0
    while i < last:
        width, advance = choice[i]
        calls[width] += 1
        i += advance
    return calls


def estimate(reference, pair, trial):
    report = analyze(reference, pair, trial)
    counts = report["counts"]
    prices = {w: counts[f"seconds{w}"]/counts[f"calls{w}"]
              for w in (1, 2, 4) if counts.get(f"calls{w}")}
    if len(prices) != 3:
        raise ValueError("Need measurements at all three widths")
    raw = json.loads(trial.read_text())
    calls = Counter()
    for prompt, run in zip(raw["prompts"][1:], raw["runs"][1:], strict=True):
        calls.update(hindsight(prompt, run["tokens"], prices))
    seconds = sum(prices[w]*n for w, n in calls.items())
    steps = report["control"]["transitions"]
    if seconds > steps / report["tps"] + 1e-8:
        raise ValueError("Measured schedule excluded")
    return dict(observed_tps=report["tps"], mean_step_ms={w: s*1000 for w, s in prices.items()},
                hindsight_calls=calls, fixed_price_hindsight_tps=steps/seconds,
                seconds_over_65_budget=seconds-steps/65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "pair", "trial"):
        parser.add_argument(name, type=Path)
    print(json.dumps(estimate(**vars(parser.parse_args())), indent=2, allow_nan=False))
