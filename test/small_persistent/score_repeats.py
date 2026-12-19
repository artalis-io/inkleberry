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


def aggregate(binary, paths, wide, dynamic=False, queue=False):
    dynamic = dynamic or queue
    if len({p.resolve() for p in paths}) != 3:
        raise ValueError("expected three separate trials")
    hashes = set()
    panels = []
    seen = set()
    prompts = set()
    for index, path in enumerate(paths):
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
        mode = "wide-aging" if wide else "aging"
        if dynamic:
            mode = f"queue-{index}" if queue else f"dynamic-{index}"
            rows = (path / "requests").read_text().splitlines()
            if len(rows) != 3 or any(
                len(row.split()) != 8192 + 512 + 1 for row in rows
            ):
                raise ValueError("invalid dynamic request panel")
            prompts.update(tuple(map(int, row.split()[:8192])) for row in rows)
        else:
            hashes.add((tuple(expected), tuple(counters(raw, wide, aging=True))))
        with redirect_stdout(StringIO()):
            panels.append(summarize(raw, mode))
    if dynamic and len(prompts) != 9:
        raise ValueError("expected nine distinct prompts")
    if not dynamic and len(hashes) != 1:
        raise ValueError("inputs or traffic differ")
    return panels


def report(trials, queue=False):
    labels = ("control 1", "aging", "control 2") if queue else ("before", "aging", "after")
    keys = (
        "rate",
        "p95_ms",
        "p99_ms",
        "prompt_GiB",
        "decode_GiB",
        "prompt_s",
        "total_s",
    )
    if "delivered_rate" in trials[0][0][0]:
        keys = (
            "rate",
            "delivered_rate",
            "p95_ms",
            "p99_ms",
            "refill_ms",
            "survivor_max_ms",
            "paired_GiB",
            "all_GiB",
            "total_s",
        )
    for key in keys:
        print(key)
        for i, label in enumerate(labels):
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
                if key in ("rate", "delivered_rate")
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wide", action="store_true")
    modes.add_argument("--dynamic", action="store_true")
    modes.add_argument("--queue", action="store_true")
    args = parser.parse_args()
    report(aggregate(args.binary, args.directories, args.wide, args.dynamic, args.queue), args.queue)
