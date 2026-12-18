#!/usr/bin/env python3
"""Compare cached Small MTP with an independent, uncached CUDA build."""

import argparse
import ctypes as C
import json
from pathlib import Path

from inkling2_small_cuda_draft import proposer
from inkling2_small_mtp import MTP_SHA256
from inkling2_small_reference import HIDDEN, PIN, checkpoint_identity
from inkling2_small_text import Shards


def check(model, receipt, source, reference, candidate, token_only=False, extended=False, full_window=False, rollover=False):
    identity = checkpoint_identity(model)
    if json.loads(receipt.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Unverified checkpoint")
    report = json.loads((source / "verification.json").read_text())
    if report["target"] != PIN["revision"] or report["mtp"] != MTP_SHA256:
        raise ValueError("Incompatible captures")
    row = 8 * HIDDEN * C.sizeof(C.c_float)
    checked = 0
    with proposer(model, Shards(model), reference) as plain, \
            proposer(model, Shards(model), candidate, reuse=True, token_only=token_only) as cached:
        for case in range(2):
            run = next(r for r in report["runs"] if r["case"] == case)
            raw = (source / f"prompt-{case}.f32").read_bytes()
            length = len(run["prompt"])
            if len(raw) != row * length or not 2 <= length <= 128:
                raise ValueError("Incomplete prompt capture")
            # Tile real taps for boundary coverage only. Start the second
            # request above the previous length to exercise identity checks.
            capacity = 1024 if full_window else (256 if extended else 128)
            if rollover:
                capacity = 2048
            history = (C.c_float * (capacity * 8 * HIDDEN)).from_buffer_copy(
                raw * ((capacity - 1) // length + 1))
            sizes = [length, 7, 8, 9, 15, 16, 18, 24, 25, 63, 64, 65, 119, 120, 127, 128]
            if extended or full_window or rollover:
                sizes += [129, 135, 136, 137, 191, 192, 193, 247, 248, 249, 255, 256]
            if full_window or rollover:
                sizes += [257, 511, 512, 513, 895, 896, 897, 1015, 1016, 1017, 1023, 1024]
            if rollover:
                sizes += [1025, 1031, 1032, 1033, 1919, 1920, 1921, 2047, 2048]
            for i, size in enumerate(sizes + [16, 16, 17]):
                if i == len(sizes) + 1:
                    C.memmove(C.addressof(history), raw[row:], row)
                count = 1 if token_only else i % 7 + 1
                args = size, history, run["tokens"][0], count
                states, logits, tokens = plain(*args)
                actual, scores, ids = cached(*args)
                if token_only:
                    if actual is not None or scores is not None:
                        raise RuntimeError("Unexpected token-only output")
                elif bytes(actual) != bytes(states) or bytes(scores) != bytes(logits):
                    raise RuntimeError(f"Draft tensor drift at case={case} positions={size} count={count}")
                if ids != tokens:
                    raise RuntimeError(f"Draft drift at case={case} positions={size} count={count}")
                checked += 1
    if checkpoint_identity(model) != identity:
        raise ValueError("Checkpoint changed during replay")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "receipt", "source", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--rollover", action="store_true", help="Exercise two 2048-position builds")
    size.add_argument("--full-window", action="store_true", help="Exercise two 1024-position builds")
    size.add_argument("--extended", action="store_true", help="Exercise two 256-position builds")
    parser.add_argument("--token-only", action="store_true", help="Check first ID against uncached full scores")
    print(json.dumps({"exact_calls": check(**vars(parser.parse_args()))}))
