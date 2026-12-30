# SPDX-License-Identifier: Apache-2.0
"""Nano synthetic held-out panel v1. Keep generated answers out of model inputs.

--generate writes JSONL in replay order. --run writes native answer records to
stdout for private storage and a score to stderr. --score replays those records.
All answers are byte-exact, including JSON formatting. Misses are measurements,
not an acceptance threshold. No generated code or tool calls are executed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PANEL_SHA256 = "7ae02ce10fda2ed8c413ea818859ac3a3d9f0bc1b01f015814d6ddbdcfa25be5"
FAMILIES = ("reasoning", "coding", "math", "multilingual", "structured", "tool", "retrieval")
MONTHS = (
    ("Spanish", "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre"),
    ("French", "janvier février mars avril mai juin juillet août septembre octobre novembre décembre"),
    ("German", "Januar Februar März April Mai Juni Juli August September Oktober November Dezember"),
    ("Italian", "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre"),
    ("Polish", "styczeń luty marzec kwiecień maj czerwiec lipiec sierpień wrzesień październik listopad grudzień"),
    ("Hungarian", "január február március április május június július augusztus szeptember október november december"),
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def tasks(i):
    # Sort by stable pseudo-random keys to vary clue order without PRNG version dependencies.
    def key(value):
        return hashlib.sha256(f"nano-tasks-v1/{i}/{value}".encode()).digest()

    names = sorted("Jo Eli Uma Ray Zoe Ivy Bo Max".split(), key=key)
    clues = sorted((f"{a} finished before {b}" for a, b in zip(names, names[1:4])), key=key)
    rank = i % 4
    place = ("first", "second", "third", "fourth")[rank]
    yield (f"Four runners. {'. '.join(clues)}. Who finished {place}? Reply only with the name.",
           names[rank])

    a, b, c = 13 + i, 2 + key("factor")[0] % 8, 1 + key("offset")[0] % 11
    program, result = (
        (f"print(sum(range({c}, {a}, {b})))", sum(range(c, a, b))),
        (f"print([{a}, {b}, {c}][::-1][1:])", [b, a]),
        (f"x = {a}\nfor j in range(3):\n    x = x // {b} + {c}\nprint(x)",
         ((a // b + c) // b + c) // b + c),
    )[i % 3]
    yield "Give only the printed output of this Python 3 code.\n" + program, str(result)

    expr, value = (
        (f"{a} * {b} + {c}", a * b + c),
        (f"the remainder of {a} divided by {b}", a % b),
        (f"({a} - {c}) * {b}", (a - c) * b),
    )[i % 3]
    yield f"Compute {expr}. Reply only with decimal digits.", str(value)

    language, months = MONTHS[i % len(MONTHS)]
    month = i // len(MONTHS)
    yield (f"Write only the standalone name of month {month + 1} of the Gregorian year in "
           f"{language}, in standard capitalization.", months.split()[month])

    flag = a > b * c
    yield (f'Output only compact JSON with keys "id","above" in that order, no spaces. '
           f'id is integer {a}. above is a boolean indicating whether id exceeds {b * c}.',
           compact({"id": a, "above": flag}))

    tool = ("lookup", "reserve", "quote")[i % 3]
    yield (f'Serialize {tool}(item="{names[4]}",count={a}) as compact JSON only, no spaces. '
           'Use this key order and structure {"name":"...","arguments":{"item":"...","count":0}}.',
           compact({"name": tool, "arguments": {"item": names[4], "count": a}}))

    records = {name: key("record/" + name).hex()[:6] for name in names}
    target = names[(i * 5 + 2) % len(names)]
    data = " ".join(f"{name}={code}" for name, code in records.items())
    yield f"{data}\nCopy only the six-character code for {target}.", records[target]


def panel():
    rows = []
    for i in range(72):
        for family, (prompt, expected) in zip(FAMILIES, tasks(i)):
            rows.append(dict(id=f"{family}-{i:02}", prompt=prompt, expected=expected))
    if len(rows) != 504 or len({row["prompt"] for row in rows}) != 504:
        raise ValueError("incomplete or duplicate prompts")
    return rows


def manifest(rows):
    return "".join(compact(row) + "\n" for row in rows).encode("utf-8")


def arguments(rows):
    args = [rows[0]["prompt"], "--typed", "--effort", "low"]
    for row in rows[1:]:
        args.extend(("--next", row["prompt"]))
    return args


def score(rows, output):
    lines = output.split(b"\n")
    if len(lines) != 2 * len(rows) + 1 or lines[-1]:
        raise ValueError("incomplete or extra records")
    correct = dict.fromkeys(FAMILIES, 0)
    misses, incomplete = [], []
    for i, row in enumerate(rows):
        answer, events = lines[2*i:2*i+2]
        name = row["id"]
        if (answer, events) == (b"incomplete", b"events 0"):
            incomplete.append(name)
        elif (not re.fullmatch(rb"(?:[0-9a-f]{2})+", answer)
              or not re.fullmatch(rb"events [1-9][0-9]{0,2}", events)
              or int(events.split()[1]) > 128):
            raise ValueError("invalid answer record for " + name)
        elif answer == row["expected"].encode().hex().encode():
            correct[name.split("-")[0]] += 1
            continue
        misses.append(name)
    return dict(panel_sha256=PANEL_SHA256, records_sha256=hashlib.sha256(output).hexdigest(),
                total=len(rows), exact=sum(correct.values()), exact_by_family=correct,
                misses=misses, incomplete=incomplete)


def compare(rows, ordered, vector):
    left, right = score(rows, ordered), score(rows, vector)
    a, b = set(left["misses"]), set(right["misses"])
    answers = [data.splitlines()[::2] for data in (ordered, vector)]
    return dict(ordered=left, vector=right, both_exact=len(rows) - len(a | b),
                ordered_only=sorted(b - a), vector_only=sorted(a - b), both_missed=sorted(a & b),
                differing_outputs=[row["id"] for row, x, y in zip(rows, *answers) if x != y])


def check(rows):
    args = arguments(rows)
    if args[0:1] + args[5::2] != [row["prompt"] for row in rows]:
        raise ValueError("prompt sequence changed")
    perfect = b"".join(row["expected"].encode().hex().encode() + b"\nevents 1\n" for row in rows)
    if set(score(rows, perfect)["exact_by_family"].values()) != {72}:
        raise ValueError("incorrect perfect score")
    changed = b"incomplete\nevents 0\n00\nevents 128\n" + perfect.split(b"\n", 4)[4]
    report = score(rows, changed)
    if report["misses"] != ["reasoning-00", "coding-00"] or report["incomplete"] != ["reasoning-00"]:
        raise ValueError("incorrect miss accounting")
    paired = compare(rows, changed, perfect)
    if paired["vector_only"] != sorted(report["misses"]) or paired["both_exact"] != 502:
        raise ValueError("incorrect paired score")
    for broken in (perfect[:-1], perfect + b"\n", perfect.replace(b"events 1", b"events 129", 1),
                   changed.replace(b"events 0", b"events 1", 1), b"x" + perfect):
        try:
            score(rows, broken)
        except ValueError:
            continue
        raise ValueError("invalid records accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--generate", action="store_true")
    modes.add_argument("--score", type=Path)
    modes.add_argument("--compare", nargs=2, type=Path, metavar=("ORDERED", "VECTOR"))
    modes.add_argument("--run", nargs=3, metavar=("CUDA_RUNTIME", "CHAT_BINARY", "CHECKPOINT"))
    args = parser.parse_args()
    rows = panel()
    data = manifest(rows)
    if hashlib.sha256(data).hexdigest() != PANEL_SHA256:
        raise SystemExit("held-out panel identity mismatch")
    if args.check:
        check(rows)
        print(len(rows), "Nano synthetic requests checked", PANEL_SHA256)
    elif args.generate:
        sys.stdout.buffer.write(data)
    elif args.compare:
        print(compact(compare(rows, *(path.read_bytes() for path in args.compare))))
    elif args.score:
        print(compact(score(rows, args.score.read_bytes())))
    else:
        guard = Path(__file__).resolve().parents[1] / "tools" / "run_cuda_smoke.py"
        batches = []
        for start in range(0, len(rows), 42):
            subset = rows[start:start + 42]
            command = [sys.executable, "-B", guard, *args.run, *arguments(subset)]
            records = subprocess.check_output(
                command, env=dict(os.environ, INKLEBERRY_TEST_GUARD_STDERR="1"))
            score(subset, records)
            batches.append(records)
        output = b"".join(batches)
        report = score(rows, output)
        sys.stdout.buffer.write(output)
        print(compact(report), file=sys.stderr)


if __name__ == "__main__":
    main()
