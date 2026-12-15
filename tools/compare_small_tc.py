#!/usr/bin/env python3
"""Compare fresh, single-prompt Small profiles without relaxing the exact qualification gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from inkling2_small_reference import EXPERTS, TOP_K, VOCAB


def capture(directory, data, n, index):
    runs = data["runs"]
    if len(runs) < 2:
        raise ValueError("Missing repeated capture")
    first = None
    for i in range(index, len(runs), len(data["prompts"])):
        run = runs[i]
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


def compare(reference, candidate, index=0):
    a, b = [json.loads((d / "generation.json").read_text()) for d in (reference, candidate)]
    dense = b.pop("dense_profile", None)
    profile = b.pop("prefill_profile", None)
    if dense is not None and (dense != "bf16x3-k32-f32-v1" or profile != "maya-nvfp4-residual-f32-v1"):
        raise ValueError("Unexpected dense profile")
    if dense and a.get("prefill_profile") == profile:
        if a.get("expert_window_rows") != b.get("expert_window_rows"):
            raise ValueError("Mismatched dense experiment windows")
        a.pop("prefill_profile")
        a.pop("expert_window_rows", None)
    if a.get("dense_profile"):
        raise ValueError("Expected control with original dense projections")
    window = b.pop("expert_window_rows", None)
    if window is not None and window not in (128, 1024, 2048, 4096):
        raise ValueError("Unknown TC expert window")
    if (profile not in ("maya-nvfp4-f16-f32-v1", "maya-nvfp4-residual-f32-v1") or a.get("prefill_profile")
            or a["generate"] != 1 or not 0 <= index < len(a["prompts"])
            or {k: v for k, v in a.items() if k != "runs"} != {k: v for k, v in b.items() if k != "runs"}):
        raise ValueError("Expected matched exact and TC prefill captures")
    n = len(a["prompts"][index])
    if (n < 2 or len(a["runs"]) != len(b["runs"]) or len(a["runs"]) < 2 * len(a["prompts"])
            or len(a["runs"]) % len(a["prompts"])):
        raise ValueError("Mismatched or empty capture")
    for i in range(index, len(a["runs"]), len(a["prompts"])):
        left, right = a["runs"][i], b["runs"][i]
        if "prefill_expert_tiers" in left or "prefill_expert_tiers" in right:
            counts = [[t["prompt_windows"] for t in run["prefill_expert_tiers"]] for run in (left, right)]
            if counts[0] != counts[1] or not sum(counts[0]):
                raise ValueError("Expert window counts differ")
    x, ref = capture(reference, a, n, index)
    y, tc = capture(candidate, b, n, index)
    missing = [0] * len(ref)
    by_position = [0] * ((n + 1023) // 1024)
    first = None
    for layer, (left, right) in enumerate(zip(ref, tc, strict=True)):
        for position, (u, v) in enumerate(zip(left, right, strict=True)):
            if u == v:
                continue
            lost = u - v
            if first is None:
                first = dict(layer=layer, position=position, removed=sorted(lost), added=sorted(v-u))
            missing[layer] += len(lost)
            by_position[position // 1024] += len(lost)
    top = [sorted(range(VOCAB), key=v.__getitem__, reverse=True)[:5] for v in (x, y)]
    def log_sum_exp(values):
        peak = max(values)
        return peak + math.log(math.fsum(math.exp(z - peak) for z in values))

    lx, ly = log_sum_exp(x), log_sum_exp(y)
    kl = math.fsum(math.exp(i-lx) * ((i-lx)-(j-ly)) for i, j in zip(x, y, strict=True))
    tv = 0.5 * math.fsum(abs(math.exp(i-lx) - math.exp(j-ly)) for i, j in zip(x, y, strict=True))
    return dict(profile=profile, dense_profile=dense, expert_window_rows=window, tokens=n,
                total_variation=tv, first_changed_route=first, changed_picks_per_1024=by_position,
                top5=top, kl_ref_tc=kl, max_abs=max(abs(i-j) for i, j in zip(x, y)),
                changed_picks_by_layer=missing, overlap=1-sum(missing)/(48*n*TOP_K))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    prompts = json.loads((args.reference / "generation.json").read_text())["prompts"]
    if not prompts:
        parser.error("No prompt captures")
    print(json.dumps([compare(args.reference, args.candidate, i) for i in range(len(prompts))], indent=2))
