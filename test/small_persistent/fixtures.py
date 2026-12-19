# SPDX-License-Identifier: Apache-2.0
"""Serialize pinned oracle token IDs for the standalone C qualification client."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("held", type=Path)
parser.add_argument("code", type=Path)
parser.add_argument("--pair", action="store_true")
parser.add_argument("--wide", action="store_true")
parser.add_argument("--generation", action="store_true")
parser.add_argument("--dynamic", type=int, choices=range(3))
parser.add_argument("--scan", action="store_true")
args = parser.parse_args()
held, code = [json.loads(p.read_bytes()) for p in (args.held, args.code)]
if args.wide:
    if (held["revision"] != "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
            or code["revision"] != held["revision"] or code["sha256"] != held["sha256"]
            or code["prefill_profile"] != "native-nvfp4x4-f32-v1"
            or held["prefill_profile"] != code["prefill_profile"]
            or code["continuation"] != "scalar-stripe-v1" or code["generate"] != 512
            or len(code["runs"]) != 2 or code["prompts"] != held["prompts"][:2]):
        raise ValueError("Mismatched long prompt oracles")
    for i, run in enumerate(code["runs"]):
        if (len(code["prompts"][i]) != 21800 or len(run["tokens"]) != 512
                or run["prefill_logits_sha256"] != held["runs"][i]["logits_sha256"]):
            raise ValueError("Mismatched long prediction")
        print(*code["prompts"][i], *run["tokens"], run["logits_sha256"])
    raise SystemExit(0)

for x in (held, code):
    if (x["revision"] != "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
            or x["continuation"] != "scalar-stripe-v1"
            or x["prefill_profile"] != "native-nvfp4x4-f32-v1"
            or x["generate"] != 512 or len(x["runs"]) != 7):
        raise ValueError("Expected the pinned Held-plain and Code-plain oracle panels")


def row(panel, i, length=8192, out=512):
    run = panel["runs"][i]
    prompt = panel["prompts"][i]
    if len(prompt) != 8192 or len(run["tokens"]) != 512:
        raise ValueError("Unexpected oracle dimensions")
    full = length == 8192 and out == 512
    print(length, out, run["prefill_logits_sha256"] if full else "-",
          run["logits_sha256"] if full else "-", *prompt[:length],
          *(run["tokens"] if full else [-1] * out))


if args.generation or args.dynamic is not None:
    selection = [(held, 0), (code, 1)]
    if args.dynamic is not None:
        if held["sha256"] != code["sha256"]:
            raise ValueError("Incompatible checkpoint hashes")
        selection = [
            [(held, 1), (code, 0), (held, 3)],
            [(code, 4), (held, 5), (code, 3)],
            [(held, 6), (code, 6), (code, 5)],
        ][args.dynamic]
    for panel, i in selection:
        run = panel["runs"][i]
        if len(panel["prompts"][i]) != 8192 or len(run["tokens"]) != 512:
            raise ValueError("Unexpected generation dimensions")
        print(*panel["prompts"][i], *run["tokens"], run["logits_sha256"])
    raise SystemExit(0)

if args.scan or args.pair:
    # Exclude original development rows. The third pair uses two code sources.
    rows = [(held, 2), (code, 3), (held, 4), (code, 5), (code, 2), (code, 6)]
    for panel, i in (rows if args.scan else [(held, 0), (code, 1)]):
        prompt, outputs = panel["prompts"][i], panel["runs"][i]["tokens"]
        if len(prompt) != 8192 or len(outputs) != 512:
            raise ValueError("Unexpected pair oracle dimensions")
        print(*prompt, *outputs[:4])
    raise SystemExit(0)

# Inject failures, then compare clean and shared worker outputs.
print(-1, -2, -3, 0)
for panel, i in [(held, 0), (code, 1)]:
    print(1)
    row(panel, i)
print(111)
for i in range(7):
    row(held, i)
row(held, 0)
row(code, 1)
row(held, 0)
row(held, 0)
for i in range(100):
    row(held if i % 2 == 0 else code, i % 3, 32 + i % 4, 4)
