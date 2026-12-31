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


def unicode_boundaries(binary, root):
    """POSIX UTF-8 argv probe against Mistral Common, without model weights."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_file(str(Path(root) / "tekken.json"))
    oracle = tokenizer.instruct_tokenizer.tokenizer
    table = Path(__file__).resolve().parents[1] / "config/nano/tekken-16.txt"
    points = {int(entry[:-1], 16) + delta for entry in table.read_text("ascii").split()
              for delta in (-1, 0, 1)}
    samples = [left + chr(cp) + right for cp in sorted(points)
               if 0 < cp <= 0x10ffff and not 0xd800 <= cp <= 0xdfff
               for left, right in (("1234", ""), ("ab", "CD"), ("!", " a"), ("  ", "123"))]
    for start in range(0, len(samples), 3000):
        batch = samples[start:start + 3000]
        rows = subprocess.check_output([binary, root, *batch]).splitlines()
        if len(rows) != len(batch):
            raise ValueError("incomplete or extra Unicode samples")
        for text, row in zip(batch, rows):
            expected = oracle.encode(text, bos=False, eos=False)
            actual = list(map(int, row.split()))
            if actual != expected:
                raise ValueError(f"{text!a}: expected {expected}, got {actual}")
    print(len(samples), "Unicode samples match")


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


# Reserve 128 tokens for the answer at the 8192-token admission limit.
# Digests cover decimal token IDs separated by one space, no trailing LF.
RECALL = (
    (4096, 558, 38, "otter", "97a087b91cb88ccbab648198bdc5de5c69744a737cb5a166ab487640586b6d14"),
    (8064, 1112, 35, "walnut", "176ae65e43d1f1f98cb409cdad7377ce2c71f194609005fb4d278b4cdf54db9b"),
)
RECALL_SYSTEM = "Reply with one lowercase word only."


def register(count, padding, answer):
    colors = ("orange", "teal", "red", "blue", "green", "purple")
    lines = ["Read the following register."]
    for i in range(count):
        if i == count // 5:
            lines.append("The secret password for the harbor is " + answer + ".")
        lines.append(f"Record {i:04d} is {colors[i % len(colors)]}.")
    return ("\n".join(lines) + "\nEnd of register." + " x" * padding +
            "\nWhat is the secret password for the harbor? Reply with the password only.")


def recall_answer(output, expected):
    record = re.fullmatch(rb"([0-9a-f]+)\nevents ([1-9][0-9]{0,2})\n", output)
    if not record or record[1] != expected.encode().hex().encode() or int(record[2]) > 128:
        raise ValueError("incorrect retrieval, invalid termination or answer length")
    return int(record[2])


def recall(binary, root, runtime=None):
    command = [binary, root]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if runtime is None:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        oracle = MistralTokenizer.from_file(str(Path(root) / "tekken.json"))
    else:
        guard = Path(__file__).resolve().parents[1] / "tools" / "run_cuda_smoke.py"
        command = [sys.executable, "-B", guard, runtime, binary, root]
        env = dict(os.environ, INKLEBERRY_TEST_GUARD_STDERR="1")
    for size, count, padding, word, expected in RECALL:
        prompt = register(count, padding, word)
        flags = ["--effort", "low", "--system", RECALL_SYSTEM]
        # --prompt-ids exits before model admission or device initialization.
        raw = subprocess.check_output([*command, prompt, "--prompt-ids", *flags], env=env)
        ids = raw.split()
        if len(ids) != size or hashlib.sha256(b" ".join(ids)).hexdigest() != expected:
            raise ValueError(f"{size} retrieval prompt changed")
        if runtime is None:
            request = ChatCompletionRequest(messages=[
                dict(role="system", content=RECALL_SYSTEM), dict(role="user", content=prompt)],
                reasoning_effort="low")
            if oracle.encode_chat_completion(request).tokens != list(map(int, ids)):
                raise ValueError(f"{size} retrieval prompt differs from Mistral Common")
            print(size, "prompt IDs match")
        else:
            output = subprocess.check_output([*command, prompt, "--typed", *flags], env=env)
            print(size, "exact retrieval, generated tokens", recall_answer(output, word), flush=True)


def check():
    for _, count, padding, word, _ in RECALL:
        prompt = register(count, padding, word)
        correct = word.encode().hex().encode() + b"\nevents 5\n"
        if prompt.count(word) != 1 or recall_answer(correct, word) != 5:
            raise ValueError("invalid recall control")
        for bad in (correct[:-1], correct*2, b"00" + correct,
                    correct.replace(b" 5", b" 129"), correct.replace(b" 5", b" 0")):
            try:
                recall_answer(bad, word)
            except ValueError:
                continue
            raise ValueError("invalid recall response accepted")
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
    modes.add_argument("--unicode", nargs=2, metavar=("HOST_ENCODE", "ROOT"))
    modes.add_argument("--prompts", nargs=2, metavar=("HOST_CHAT", "ROOT"))
    modes.add_argument("--run", nargs=3, metavar=("CUDA_RUNTIME", "DEVICE_CHAT", "ROOT"))
    modes.add_argument("--recall-prompts", nargs=2, metavar=("HOST_CHAT", "ROOT"))
    modes.add_argument("--recall-run", nargs=3, metavar=("CUDA_RUNTIME", "DEVICE_CHAT", "ROOT"))
    args = parser.parse_args()
    check()
    if args.recall_prompts:
        recall(*args.recall_prompts)
    if args.recall_run:
        runtime, binary, root = args.recall_run
        recall(binary, root, runtime)
    if args.unicode:
        unicode_boundaries(*args.unicode)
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
