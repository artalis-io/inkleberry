# SPDX-License-Identifier: Apache-2.0
"""Summarize repeated score trials. Keep both lane orders together when resampling."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
from statistics import median

from pair_report import summarize
from scores import counters


def aggregate(binary, paths, wide):
    if len({p.resolve() for p in paths}) != 3:
        raise ValueError("expected three separate trials")
    hashes = set()
    panels = []
    seen = set()
    for path in paths:
        raw = path / "results"
        digest = sha256(raw.read_bytes()).digest()
        if digest in seen:
            raise ValueError("duplicate result")
        seen.add(digest)
        expected = [
            sha256(f.read_bytes()).hexdigest() for f in (binary, path / "requests")
        ]
        if [
            line.split()[0]
            for line in (path / "inputs.sha256").read_text().splitlines()
        ] != expected:
            raise ValueError("binary or request digest mismatch")
        hashes.add((tuple(expected), tuple(counters(raw, wide, aging=True))))
        with redirect_stdout(StringIO()):
            panels.append(summarize(raw, "wide-aging" if wide else "aging"))
    if len(hashes) != 1:
        raise ValueError("inputs or traffic differ")
    return panels


def report(trials):
    for key in (
        "rate",
        "p95_ms",
        "p99_ms",
        "prompt_GiB",
        "decode_GiB",
        "prompt_s",
        "total_s",
    ):
        print(key)
        for i, label in enumerate(("before", "aging", "after")):
            values = [order[key] for t in trials for order in t[i]]
            print(
                label,
                "median/min/max",
                *(round(f(values), 3) for f in (median, min, max)),
            )
        # Every resampled trial contributes both AB and BA with their own controls.
        deltas = [
            [200 * b[key] / (a[key] + c[key]) - 100 for a, b, c in zip(*t, strict=True)]
            for t in trials
        ]
        repeats = [
            median(x for pair in sample for x in pair)
            for sample in product(deltas, repeat=len(trials))
        ]
        print(
            "paired median % and resampled range",
            *(
                round(x, 2)
                for x in (median(sum(deltas, [])), min(repeats), max(repeats))
            ),
        )
        print(
            "beat both",
            sum(
                b[key] > max(a[key], c[key])
                if key == "rate"
                else b[key] < min(a[key], c[key])
                for t in trials
                for a, b, c in zip(*t, strict=True)
            ),
            "/ 6",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directories", type=Path, nargs=3)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    report(aggregate(args.binary, args.directories, args.wide))
