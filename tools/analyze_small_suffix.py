#!/usr/bin/env python3
"""Causal single-token suffix proposals for Small. Offline replay, no timing claims."""
import argparse
import json
from pathlib import Path
import subprocess

from analyze_small_lookup import PIN, VOCAB, schedule, solo_rotation, summarize


class Suffix:
    """Predict the next token after the latest occurrence of a committed suffix."""

    def __init__(self, length, window):
        if not 1 <= length < window:
            raise ValueError("A suffix needs room for its continuation")
        self.length = length
        self.window = window
        self.history = []
        self.last = {}

    def push(self, token):
        if len(self.history) >= self.length:
            self.last[tuple(self.history[-self.length:])] = len(self.history)
        self.history.append(token)

    def predict(self):
        index = self.last.get(tuple(self.history[-self.length:]))
        if index is None or index - self.length < len(self.history) - self.window:
            return None
        return self.history[index]


def predictions(prompt, tokens, length, window):
    index = Suffix(length, window)
    for token in prompt[-window:]:
        index.push(token)
    for current in tokens[:-1]:
        index.push(current)
        yield index.predict()


def consensus_predictions(prompt, tokens):
    """Independent forward index of committed continuations by two-token key."""
    history = []
    followers = {}

    def push(token):
        if len(history) >= 2:
            followers.setdefault(tuple(history[-2:]), []).append(len(history))
        history.append(token)

    for token in prompt[-8192:]:
        push(token)
    for token in tokens[:-1]:
        push(token)
        offsets = followers.get(tuple(history[-2:]), ())
        first = max(0, len(history) - 8192)
        for size in range(16, 1, -1):
            suffix = history[-size:]
            choices = {history[i] for i in offsets if i >= first + size and history[i-size:i] == suffix}
            if choices:
                yield next(iter(choices)) if len(choices) == 1 else None
                break
        else:
            yield None


def matches(prompt, tokens, length, window):
    guesses = predictions(prompt, tokens, length, window)
    for guess, following in zip(guesses, tokens[1:], strict=True):
        yield -1 if guess is None else int(guess == following)


def check_native(requests, executable):
    lines = []
    for prompt, run in requests:
        tokens = run["tokens"]
        lines.append(" ".join(map(str, [len(prompt), len(tokens), *prompt, *tokens])))
    output = subprocess.run([executable.resolve()], input="\n".join(lines)+"\n", text=True,
                            stdout=subprocess.PIPE, check=True, timeout=60).stdout
    for line, (prompt, run) in zip(output.splitlines(), requests, strict=True):
        expected = [-1 if token is None else token for token in predictions(prompt, run["tokens"], 4, 8192)]
        if list(map(int, line.split())) != expected:
            raise ValueError("Native proposal mismatch")


def evaluate(path, executable):
    report = json.loads(path.read_text())
    solo_rotation([path])
    if (any(report.get(key) != PIN[key] for key in ("checkpoint", "revision", "sha256"))
            or report.get("continuation") != "scalar-stripe-v1" or len(report["runs"]) < 2):
        raise ValueError("Expected pinned Small striped scalar continuation")
    requests = list(zip(report["prompts"], report["runs"], strict=True))
    for prompt, run in requests:
        if any(type(t) is not int or not 0 <= t < VOCAB for seq in (prompt, run["tokens"]) for t in seq):
            raise ValueError("Invalid token ID")
    check_native(requests, executable)
    for window in (8192, 32768):
        for length in (1, 2, 3, 4, 8, 16):
            rows = [schedule(list(matches(prompt, run["tokens"], length, window)), run["decode_seconds"], 2)
                    for prompt, run in requests[1:]]
            summary = summarize(rows, 2)
            steps, calls = summary["transitions"], summary["checks"]
            remaining = sum(row["total_s"] - row["covered_s"] for row in rows)
            summary["budget_50_ms"] = 1000 * (steps/50 - remaining) / calls if calls else None
            yield dict(window=window, length=length, fresh=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(evaluate(args.report, args.executable)), allow_nan=False, indent=2))
