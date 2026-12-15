#!/usr/bin/env python3
"""Compare fresh, single-prompt Small profiles without relaxing the exact qualification gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from inkling2_small_reference import EXPERTS, TOP_K, VOCAB


def capture(directory, data, n):
    runs = data["runs"]
    if len(runs) < 2:
        raise ValueError("Missing repeated capture")
    first = None
    for i, run in enumerate(runs):
        raw = (directory / f"logits-{i}.f32").read_bytes()
        routes = (directory / f"prompt-{i}.jsonl").read_bytes()
        key = (hashlib.sha256(raw).hexdigest(), hashlib.sha256(routes).hexdigest(), run["tokens"])
        if (not run["prompt_trace"] or key[0] != run["logits_sha256"]
                or (first is not None and key != first)):
            raise ValueError("Logits, route packets or prediction drifted between repeats")
        first = key
    logits = struct.unpack(f"<{VOCAB}f", raw)
    if not all(map(math.isfinite, logits)) or [max(range(VOCAB), key=logits.__getitem__)] != first[2]:
        raise ValueError("Invalid prediction")
    layers = [[] for _ in range(48)]
    for line in routes.splitlines():
        layer, picks = json.loads(line)
        if not 0 <= layer < 48 or not picks or len(picks) % TOP_K:
            raise ValueError("Malformed route packet")
        for j in range(0, len(picks), TOP_K):
            ids = picks[j:j+TOP_K]
            if ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= EXPERTS:
                raise ValueError("Invalid expert IDs")
            layers[layer].append(set(ids))
    if any(len(layer) != n for layer in layers):
        raise ValueError("Incomplete route trace")
    return logits, layers


def compare(reference, candidate):
    a, b = [json.loads((d / "generation.json").read_text()) for d in (reference, candidate)]
    profile = b.pop("prefill_profile", None)
    if (profile not in ("maya-nvfp4-f16-f32-v1", "maya-nvfp4-residual-f32-v1") or a.get("prefill_profile")
            or a["generate"] != 1 or len(a["prompts"]) != 1
            or {k: v for k, v in a.items() if k != "runs"} != {k: v for k, v in b.items() if k != "runs"}):
        raise ValueError("Expected matched exact and TC prefill captures")
    n = len(a["prompts"][0])
    if n < 2 or len(a["runs"]) != len(b["runs"]):
        raise ValueError("Mismatched or empty capture")
    x, ref = capture(reference, a, n)
    y, tc = capture(candidate, b, n)
    missing = [sum(len(i - j) for i, j in zip(r, t, strict=True)) for r, t in zip(ref, tc, strict=True)]
    top = [sorted(range(VOCAB), key=v.__getitem__, reverse=True)[:5] for v in (x, y)]
    def log_sum_exp(values):
        peak = max(values)
        return peak + math.log(math.fsum(math.exp(z - peak) for z in values))

    lx, ly = log_sum_exp(x), log_sum_exp(y)
    kl = math.fsum(math.exp(i-lx) * ((i-lx)-(j-ly)) for i, j in zip(x, y, strict=True))
    return dict(profile=profile, tokens=n, top5=top, kl_ref_tc=kl, max_abs=max(abs(i-j) for i, j in zip(x, y)),
                changed_picks_by_layer=missing, overlap=1-sum(missing)/(48*n*TOP_K))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
