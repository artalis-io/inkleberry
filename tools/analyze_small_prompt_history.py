"""Optimistic prefetch coverage from earlier prompt and continuation routes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from analyze_small_pair_uploads import resident_bytes, solo_causes


def prompt_rows(lines, length, demand):
    layers = []
    for layer, picks in map(json.loads, lines):
        if layer != len(layers) or layer >= 48 or len(picks) != length * 8:
            raise ValueError("Expected one full prompt pass")
        if Counter(picks) != {int(e): n for e, n in demand[layer].items()}:
            raise ValueError("Prompt picks differ from continuation demand")
        rows = [tuple(picks[i:i+8]) for i in range(0, len(picks), 8)]
        if any(len(set(row)) != 8 or not 0 <= min(row) <= max(row) < 384 for row in rows):
            raise ValueError("Invalid prompt route")
        layers.append(rows)
    if len(layers) != 48:
        raise ValueError("Missing prompt layers")
    return list(zip(*layers))


CUTS = (1, 4, 12, 24)


def coverage(history, prompt, trace, tokens):
    """Use one earlier position per predictor. Resolve equal overlaps by recency."""
    if len(history) != len(prompt) or len(trace["routes"]) != 48 * (len(tokens)-1):
        raise ValueError("Missing history")
    index = defaultdict(list)
    last = {}

    def add(position, token, row):
        last[token] = position
        for layer in range(max(CUTS)):
            for e in row[layer]:
                index[layer, e].append(position)

    rows = list(history)
    for i, token in enumerate(prompt):
        add(i, token, rows[i])
    # A bank outside this growing set cannot be resident. Treat all banks
    # ever resident as still present, ignoring evictions for a waste floor.
    seen = {tuple(key) for stripe in trace["initial"] for key in stripe}
    result = Counter(upload=0, same=0, union=0)
    for step, token in enumerate(tokens[:-1]):
        start = 48*step
        current = [r[1] for r in trace["routes"][start:start+48]]
        scores = Counter()
        best = (-1, -1)
        guesses = {}
        if token in last:
            guesses["same"] = last[token]
        for layer, picks in enumerate(current):
            size = resident_bytes(layer)
            missing = {e for stripe in trace["decode_fills"][start+layer] for _, e in stripe}
            result["upload"] += len(missing)*size
            found = set()
            wasted = set()
            for kind, position in guesses.items():
                predicted = rows[position][layer]
                hits = missing.intersection(predicted)
                unused = {e for e in predicted if e not in picks and (layer, e) not in seen}
                result[kind] += len(hits)*size
                result[kind+"_waste"] += len(unused)*size
                found.update(hits)
                wasted.update(unused)
            # Repeated selection of one neighbor is only one vote.
            votes = Counter(e for p in set(guesses.values()) for e in rows[p][layer])
            for n in (2, 3):
                result[f"votes{n}"] += sum(votes[e] >= n for e in found)*size
                result[f"votes{n}_waste"] += sum(votes[e] >= n for e in wasted)*size
            result["union"] += len(found)*size
            result["union_waste"] += len(wasted)*size
            seen.update((layer, e) for e in missing)
            # A layer's picks can inform later layers only.
            if layer < max(CUTS):
                for e in picks:
                    for position in index[layer, e]:
                        scores[position] += 1
                        if (scores[position], position) > best:
                            best = scores[position], position
                if layer+1 in CUTS and best[1] >= 0:
                    guesses[f"after{layer+1}"] = best[1]
                    if layer == 0:
                        for minimum in (6, 7, 8):
                            if best[0] >= minimum:
                                guesses[f"match{minimum}"] = best[1]
        add(len(rows), token, current)
        rows.append(current)
    return dict(result)


def analyze(control, directory):
    panel = json.loads((directory / "generation.json").read_text())
    for verified in solo_causes(control, directory):
        i = verified["run"]
        trace = json.loads((directory / f"continuation-{i}.json").read_text())
        prompt = panel["prompts"][i if panel["prompt_turnover"] else 0]
        with (directory / f"prompt-{i}.jsonl").open() as lines:
            history = prompt_rows(lines, len(prompt), trace["demand"])
        result = coverage(history, prompt, trace, panel["runs"][i]["tokens"])
        if result["upload"] != verified["lookback_bytes"]["upload"]:
            raise ValueError("Unreconciled upload bytes")
        yield dict(run=i, steps=verified["steps"], **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for output in analyze(args.control, args.directory):
        print(json.dumps(output), flush=True)
