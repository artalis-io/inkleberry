#!/usr/bin/env python3
"""Regroup two already queued Small cohorts using only prompt token pairs."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path


def partition(prompts):
    if len(prompts) != 8:
        raise ValueError("Expected eight queued requests")
    ids = range(8)
    vectors = [Counter(zip(p, p[1:])) for p in prompts]
    pairs = {(i, j): sum((vectors[i] & vectors[j]).values()) for i, j in combinations(ids, 2)}

    def score(first):
        return sum(n for (i, j), n in pairs.items() if (i in first) == (j in first))

    # Anchor the oldest request. Lexical tie breaking preserves FIFO on flat scores.
    first = max(((0, *others) for others in combinations(range(1, 8), 3)), key=score)
    return list(first) + [i for i in ids if i not in first]


def order(prompts):
    if (len(prompts) != 28 or any(len(p) != 128 for p in prompts)
            or len(set(map(tuple, prompts))) != 28):
        raise ValueError("Expected 28 distinct 128-token inputs")
    indices = list(range(4))  # Keep the cold cohort identical.
    for start in range(4, 28, 8):
        indices.extend(start+i for i in partition(prompts[start:start+8]))
    return indices


def permute(solo, indices):
    if sorted(indices) != list(range(len(solo["prompts"]))) or len(indices) != len(solo["runs"]):
        raise ValueError("Incomplete independent controls")
    return {**solo, **{k: [solo[k][i] for i in indices] for k in ("prompts", "runs")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prompts = [list(map(int, row.split())) for row in args.panel.read_text().splitlines()]
    indices = order(prompts)
    solo = json.loads(args.reference.read_text())
    if prompts != solo["prompts"]:
        raise ValueError("Independent controls differ from the input panel")
    aligned = permute(solo, indices)
    args.out.mkdir()
    (args.out/"panel").write_text("".join(" ".join(map(str, p))+"\n" for p in aligned["prompts"]))
    (args.out/"reference.json").write_text(json.dumps(aligned))
    print(json.dumps(indices))
