#!/usr/bin/env python3
"""Replay Small greedy continuations through the native lookup index, without GPU timing."""
import argparse
import json
import math
from pathlib import Path
import subprocess

from benchmark_small_campaign import solo_rotation
from inkling2_small_reference import PIN, VOCAB


def schedule(matches, gaps, width):
    """Offer a full block or advance by one scalar step. Include the correction token."""
    if (width not in (2, 4, 8) or len(matches) != len(gaps) or not gaps
            or any(not math.isfinite(g) or g <= 0 for g in gaps)
            or any(type(n) is not int or not -1 <= n <= min(7, len(gaps) - i)
                   for i, n in enumerate(matches))):
        raise ValueError("Invalid lookup trace")
    pos = calls = accepted = 0
    covered = 0.0
    while pos < len(gaps):
        n = matches[pos]
        advance = 1
        if n >= 0 and pos + width <= len(gaps):
            calls += 1
            advance += min(n, width - 1)
            accepted += advance - 1
            covered += sum(gaps[pos:pos + advance])
        pos += advance
    return dict(transitions=pos, scalar_steps=pos-calls-accepted, checks=calls,
                accepted=accepted, covered_s=covered, total_s=sum(gaps))


def summarize(rows, width):
    steps, checks, accepted, covered, total = (
        sum(row[k] for row in rows) for k in ("transitions", "checks", "accepted", "covered_s", "total_s"))
    # Hold the uncovered scalar timings fixed. Negative target budgets
    # mean even a zero-cost verifier would miss the goal on this trace.
    uncovered = total - covered
    return dict(width=width, transitions=steps, checks=checks, accepted=accepted,
                scalar_steps=steps-checks-accepted, scalar_tps=steps/total,
                useful_per_check=1 + accepted/checks if checks else None,
                break_even_ms=1000*covered/checks if checks else None,
                budget_40_ms=1000*(steps/40 - uncovered)/checks if checks else None,
                free_verifier_tps=steps/uncovered if steps > 0 and uncovered > 0 else None)


def replay(path, executable):
    report = json.loads(path.read_text())
    if len(report.get("runs", [])) < 2:
        raise ValueError("Expected initial and fresh requests")
    solo_rotation([path])
    if (any(report.get(key) != PIN[key] for key in ("checkpoint", "revision", "sha256"))
            or report.get("continuation") != "scalar-stripe-v1"):
        raise ValueError("Expected pinned Small striped scalar continuation")
    lines = []
    runs = report["runs"]
    for prompt, run in zip(report["prompts"], runs, strict=True):
        tokens = run["tokens"]
        if any(type(t) is not int or not 0 <= t < VOCAB for seq in (prompt, tokens) for t in seq):
            raise ValueError("Invalid token ID")
        tail = prompt[-8192:]
        lines.append(" ".join(map(str, [len(tail), len(tokens), *tail, *tokens])))
    output = subprocess.run([executable.resolve()], input="\n".join(lines)+"\n", text=True,
                            stdout=subprocess.PIPE, check=True, timeout=60).stdout
    traces = [list(map(int, row.split())) for row in output.splitlines()]
    result = []
    for width in (2, 4, 8):
        rows = [schedule(trace, run["decode_seconds"], width)
                for trace, run in zip(traces, runs, strict=True)]
        result.append(dict(fresh=summarize(rows[1:], width), rows=rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.report, args.executable), allow_nan=False, indent=2))
