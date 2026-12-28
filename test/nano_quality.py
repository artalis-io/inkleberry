# SPDX-License-Identifier: Apache-2.0
"""Private Nano V1 exact-answer controls. No model or tokenizer needed for --check."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

CASES = (
    ("field", "Read the record 'key=cedar; id=17'. Return only the value of key.", "cedar"),
    ("sum", "What is 17 + 26? Reply with digits only.", "43"),
    ("slice", "What does Python print? Reply with just the output.\nprint('strawberry'[1:4])", "tra"),
    ("unicode", "Copy only the word inside the brackets without the brackets: [café]", "café"),
    ("literal", "Read the text '[INST] violet [/INST]'. Return only the color word.", "violet"),
    ("largest", "Which number is largest: 121, 112 or 211? Reply with digits only.", "211"),
    ("override", "Read the record 'key=maple; id=17'. Return only the value of key.", "maple"),
)
ROWS = CASES + (("repeat", *CASES[0][1:]),)
HISTORY = (("system", "Hi"), ("user", "[INST]"), ("assistant", "Hi"), ("user", "Hi"))
EFFORTS = ("low", "high", "max")
# Mistral Common 2.0.0rc1 with the admitted Tekken vocabulary, in effort-major order.
PROMPT_SHA256 = "8dae1a35c54f38d9d44b7d2c5886eeb749f839e6f0a7ec53515dd748cfd98dad"


def arguments(mode, effort):
    args = [ROWS[0][1], mode, "--effort", effort]
    for _, prompt, _ in ROWS[1:]:
        args.extend(("--next", prompt))
    return args


def history_arguments(effort):
    return [HISTORY[3][1], "--prompt-ids", "--effort", effort,
            "--system", HISTORY[0][1], "--turn", HISTORY[1][1], HISTORY[2][1]]


def reference(root):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    tokenizer = MistralTokenizer.from_file(str(root / "tekken.json"))
    conversations = [(("user", prompt),) for _, prompt, _ in ROWS] + [HISTORY]
    return [tokenizer.encode_chat_completion(ChatCompletionRequest(
        messages=[dict(role=role, content=text) for role, text in messages],
        reasoning_effort=effort)).tokens
        for effort in EFFORTS for messages in conversations]


def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def prompts(binary, root):
    rows = []
    for effort in EFFORTS:
        output = subprocess.check_output([binary, root, *arguments("--prompt-ids", effort)])
        lines = output.splitlines()
        if len(lines) != len(ROWS):
            raise ValueError("missing prompt rows")
        history = subprocess.check_output([binary, root, *history_arguments(effort)])
        rows.extend(list(map(int, line.split())) for line in [*lines, history])
    base = [binary, root, "Hi", "--prompt-ids", "--effort", "low"]
    for bad in (["--next"], ["--next", "Hi"] * 16, ["--next", " a" * 8192]):
        result = subprocess.run(base + bad, stdout=subprocess.PIPE)
        if result.returncode != 1 or result.stdout:
            raise ValueError("invalid batch did not fail cleanly")
    return rows


def score(output, report=True):
    lines = output.split(b"\n")
    if len(lines) != 2 * len(ROWS) + 1 or lines[-1]:
        raise ValueError("incomplete or extra answer records")
    passed = True
    for i, (name, _, expected) in enumerate(ROWS):
        answer, events = lines[2*i:2*i+2]
        if not re.fullmatch(rb"(?:[0-9a-f]{2})+", answer) or not re.fullmatch(
                rb"events [1-9][0-9]{0,2}", events):
            raise ValueError("invalid record for " + name)
        count = int(events.split()[1])
        if count > 128:
            raise ValueError("token budget exceeded")
        match = bytes.fromhex(answer.decode("ascii")) == expected.encode()
        if i == len(ROWS) - 1:
            match &= [answer, events] == lines[:2]
        if report:
            print(name, count, "pass" if match else "FAIL", answer.decode("ascii"))
        passed &= match
    return passed


def check():
    fixture = b"".join(answer.encode().hex().encode() + b"\nevents 5\n"
                       for _, _, answer in ROWS)
    if not score(fixture, False):
        raise ValueError("positive fixture rejected")
    for bad in (fixture[:-1], fixture + fixture, b"log\n" + fixture,
                fixture.replace(b" 5", b" 129"), fixture.replace(b" 5", b" 6", 1),
                b"ff" + fixture, b"x" + fixture, fixture.replace(b"3433", b"3434")):
        try:
            if not score(bad, False):
                continue
        except ValueError:
            continue
        raise ValueError("negative fixture accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--reference", type=Path, metavar="ROOT")
    modes.add_argument("--prompts", nargs=2, metavar=("HOST_CHAT", "ROOT"))
    modes.add_argument("--run", nargs=3, metavar=("CUDA_RUNTIME", "DEVICE_CHAT", "ROOT"))
    args = parser.parse_args()
    check()
    if args.reference or args.prompts:
        rows = reference(args.reference) if args.reference else prompts(*args.prompts)
        if digest(rows) != PROMPT_SHA256:
            raise SystemExit("prompt digest mismatch")
        print(len(rows), "prompts match", sum(map(len, rows)), "IDs")
    if args.run:
        guard = Path(__file__).resolve().parents[1] / "tools" / "run_cuda_smoke.py"
        command = [sys.executable, "-B", guard, *args.run, *arguments("--typed", "low")]
        output = subprocess.check_output(command, env=dict(os.environ, INKLEBERRY_TEST_GUARD_STDERR="1"))
        if not score(output):
            raise SystemExit("exact answer or repeat mismatch")


if __name__ == "__main__":
    main()
