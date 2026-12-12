#!/usr/bin/env python3
"""Generate fixed, non-private text prompts for the CPU context qualification."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    sections = [
        f"Observation {i}: Station {i % 17} recorded a temperature of "
        f"{(13 * i) % 31 - 8} degrees. The field team checked the battery "
        f"and scheduled the next inspection for day {i % 28 + 1}.\n"
        for i in range(1, 100)
    ]
    prompts = (
        ("Field station inspection log. Use the records below to identify maintenance trends.\n\n"
         + "".join(sections), 1029),
        ("The river gauge stopped reporting last night. Before changing the alert threshold, "
         "look at the neighboring station and compare the latest readings with the maintenance log.", 19),
    )
    for text, count in prompts:
        ids = json.loads(subprocess.check_output(
            [args.cli, "tokenize", str(args.tokenizer), text], text=True
        ))
        if len(ids) < count or any(not 0 <= int(token) < 200058 for token in ids[:count]):
            raise SystemExit("Tokenizer did not supply valid IDs for the fixture")
        print(" ".join(map(str, ids[:count])))


if __name__ == "__main__":
    main()
