# SPDX-License-Identifier: Apache-2.0
"""Replay measured independent Small histories before testing cache alternatives."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import argparse
from statistics import median

from replay import load, replay
from pair_report import summarize


def paired(a, b):
    # Native stage_picks sees lane zero first. Counter addition preserves that order.
    prompts = [(-2, layer, ids) for _, layer, ids in a[:48]] + b[:48]
    return prompts + [
        (step, layer, ids + other)
        for (step, layer, ids), (_, _, other) in zip(a[48:], b[48:], strict=True)
    ]


def counters(path, wide, aging=False):
    with redirect_stdout(StringIO()):
        summarize(
            path, ("wide-" if wide else "") + ("aging" if aging else "interference")
        )
    lines = path.read_text().splitlines()
    prompts = [int(s.split("=")[1]) for s in lines if s.startswith("prompt_uploaded=")]
    decode = [int(s.split("uploaded=")[1]) for s in lines if s.startswith("width=")]
    return list(zip(prompts, decode, strict=True))


def inspect(panels, index, step, scores, pools):
    if index not in (2, 3, 4, 5):
        return
    # Look ahead for reporting only. Eviction never receives this information.
    future = Counter()
    start = (step + 2) * 48
    for _, layer, ids in panels[index][start : start + 128 * 48]:
        future.update(384 * layer + e for e in ids)
    live = [k for pool in pools for k in pool.live]
    cap = 31 if step else 28
    hot = [k for k in live if scores[k] == cap]
    cold = [k for k in live if scores[k] != cap]

    def reuse(keys):
        return (
            round(100 * sum(k in future for k in keys) / len(keys), 2) if keys else None
        )

    print(
        "snapshot",
        index,
        step,
        "resident cap %",
        round(100 * len(hot) / len(live), 2),
        "reuse % capped/other",
        reuse(hot),
        reuse(cold),
    )


def tails(path, trial):
    # The validated report includes two isolated panels and six paired panels.
    times = [
        float(line.split("ms=")[1])
        for line in path.read_text().splitlines()
        if line.startswith("step=")
    ]
    for i, (_, _, _, ticks) in enumerate(trial[2:], 2):
        intervals = times[i * 511 : (i + 1) * 511]
        slow = sorted(range(511), key=intervals.__getitem__, reverse=True)[:6]
        largest = sorted(range(511), key=ticks.__getitem__, reverse=True)[:6]
        updates = (128, 256, 384) if i in (4, 5) else ()
        print(
            "panel",
            i,
            "largest-six overlap",
            len(set(slow) & set(largest)),
            "p99 GiB",
            round(ticks[largest[-1]] / 2**30, 3),
            "median GiB all/slowest",
            round(median(ticks) / 2**30, 3),
            round(median(ticks[j] for j in slow) / 2**30, 3),
            "slowest steps",
            [j + 1 for j in slow],
            "halving ms",
            [round(intervals[j], 2) for j in updates],
        )


def analyze(trace, report, wide, candidate=None):
    requests = trace.with_name("requests").read_bytes()
    for path in (report, candidate):
        if path and path.with_name("requests").read_bytes() != requests:
            raise ValueError("route and native inputs differ")
    with redirect_stdout(StringIO()):
        summarize(trace.with_name("results"), "wide-routes" if wide else "routes")
    a, b = load(trace, prompt=21800 if wide else 8192, steps=511, widths=(1, 1))
    orders = [paired(a, b), paired(b, a)]
    panels = [a, b] + orders * 3
    last = "scan-last"
    modes = [last] * 4 + ["scan"] * 2 + [last] * 2

    def record(*args):
        if 2 <= args[0] <= 5:
            inspect(panels, *args)

    result = replay(panels, modes, wide=wide, observe=record)
    measured = counters(report, wide)
    if result != measured:
        raise ValueError(f"replay {result} differs from native {measured}")
    print("Verified 8 panels, prompt and decode bytes")
    if candidate:
        modes[4:6] = ["scan-mean-age"] * 2
        trial = replay(panels, modes, budget=0, wide=wide, decay_interval=128)
        if [row[:2] for row in trial] != counters(candidate, wide, aging=True):
            raise ValueError("aging panel traffic differs from replay")
        print("Verified 8 aging panels, prompt and decode bytes")
        tails(candidate, trial)
        return
    for mode, age in [
        (last, 0),
        ("scan", 0),
        ("scan-mean", 0),
        ("scan-max", 0),
        (last, 32),
        (last, 128),
        ("scan-max", 32),
        ("scan-max", 128),
        ("scan-mean", 128),
        ("scan", 128),
        ("scan", 64),
        ("scan-max", 64),
        ("scan-mean", 64),
    ]:
        policy = mode + "-age" if age else mode
        trial = replay(
            panels[:6], modes[:4] + [policy] * 2, wide=wide, decay_interval=age
        )[-2:]
        print(
            mode,
            age,
            "AB BA prefill/decode GiB",
            [[round(n / 2**30, 2) for n in row] for row in trial],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument(
        "--candidate", type=Path, help="verify the native aging run instead of sweeping"
    )
    args = parser.parse_args()
    analyze(args.trace, args.report, args.wide, args.candidate)
