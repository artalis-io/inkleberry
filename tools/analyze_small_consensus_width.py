"""Price wider causal consensus checks on exact measured two-row boundaries."""
import argparse
from collections import Counter
import json
from pathlib import Path

from compare_small_suffix import compare


def draft(history, width):
    """Continue tentative IDs only while longest suffix matches agree."""
    ids = list(history[-8192:])
    # Search backward for the final bigram. Compare only committed IDs
    # and this draft's own guesses. An overlapping match is legal.
    for _ in range(width - 1):
        best, choice = 1, None
        first = max(0, len(ids) - 8192)
        for end in range(len(ids) - 1, first + 1, -1):
            if ids[end-1] != ids[-1] or ids[end-2] != ids[-2]:
                continue
            length = 2
            while length < min(16, end-first) and ids[end-length-1] == ids[-length-1]:
                length += 1
            if length > best:
                best, choice = length, ids[end]
            elif length == best and ids[end] != choice:
                choice = None
        if choice is None:
            break
        ids.append(choice)
        yield choice


def replay(prompt, run, width):
    """Replace whole checks only. The first wrong draft consumes one correction."""
    if width not in (4, 8):
        raise ValueError("Expected four or eight rows")
    tokens = run["tokens"]
    events = iter(zip(run["suffix_events"], run["step_seconds"], strict=True))
    totals = Counter()
    pos = 0
    for (guess, advance), seconds in events:
        remaining = len(tokens) - 1 - pos
        guesses = list(draft(prompt[-8192:] + tokens[:pos+1], width)) if remaining >= width else []
        if len(guesses) < width-1:
            totals["unchanged_s"] += seconds
            pos += advance
            continue
        useful = 1
        for offset, token in enumerate(guesses, 1):
            if token != tokens[pos+offset]:
                break
            useful += 1
        covered = 0
        while True:
            if guess != guesses[covered] or advance != 1 + (guess == tokens[pos+covered+1]):
                raise ValueError("Draft differs from two-row verifier")
            covered += advance
            totals["replaced_s"] += seconds
            totals["pairs"] += 1
            if covered >= useful:
                break
            (guess, advance), seconds = next(events)
        if covered != useful:
            raise ValueError("Draft crosses a measured event boundary")
        totals[f"advance{useful}"] += 1
        totals["checks"] += 1
        totals["useful"] += useful
        pos += useful
    if pos != len(tokens)-1:
        raise ValueError("Incomplete continuation")
    totals["steps"] = pos
    return totals


def analyze(reference, pair):
    verified = compare(reference, pair)
    if verified["policy"] != "suffix2-16-consensus-v1":
        raise ValueError("Expected consensus verification")
    data = json.loads(pair.read_text())
    for width in (4, 8):
        rows = [replay(prompt, run, width)
                for prompt, run in zip(data["prompts"], data["runs"], strict=True)]
        total = Counter()
        for row in rows[1:]:
            total.update(row)
        if abs(total["unchanged_s"] + total["replaced_s"] - verified["fresh"]["trial_s"]) > 1e-8:
            raise ValueError("Time partition differs")
        n = total["checks"]
        yield dict(width=width, warm=total, rows=rows,
                   tie_ms=1000*total["replaced_s"]/n if n else None,
                   budget_50_ms=1000*(total["steps"]/50 - total["unchanged_s"])/n if n else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(analyze(args.reference, args.pair)), indent=2, allow_nan=False))
