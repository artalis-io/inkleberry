#!/usr/bin/env python3
"""Turn prompt and continuation text into pinned Small routing inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from inkling2_small_reference import PIN

TOKENIZERS_VERSION = "0.22.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("workloads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer, __version__

    if __version__ != TOKENIZERS_VERSION:
        parser.error(f"Install tokenizers=={TOKENIZERS_VERSION}")
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != PIN["sha256"]["tokenizer.json"]:
        parser.error("The tokenizer hash differs from the pinned checkpoint")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    workloads = json.loads(args.workloads.read_text())
    cases = {}
    for name, workload in workloads.items():
        prompt = tokenizer.encode(workload["prompt"], add_special_tokens=False).ids
        full = tokenizer.encode(workload["prompt"] + workload["continuation"],
                                add_special_tokens=False).ids
        if not prompt or len(full) <= len(prompt) or full[:len(prompt)] != prompt:
            parser.error(f"{name}: prompt and continuation must end on token boundaries")
        if len(full) > 1024:
            parser.error(f"{name}: exceeds the standalone driver's 1,024-position cap")
        cases[name] = dict(prompt=prompt, continuation=full[len(prompt):])
    if not cases:
        parser.error("Expected at least one workload")
    args.output.mkdir()
    for name, case in cases.items():
        if not name or Path(name).name != name or name in (".", ".."):
            parser.error(f"Invalid case filename: {name!r}")
        (args.output / f"{name}.json").write_text(json.dumps({name: case}, indent=2) + "\n")


if __name__ == "__main__":
    main()
