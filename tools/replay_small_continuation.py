#!/usr/bin/env python3
"""Replay measured scalar routes against prefill's two expert stripes."""
import argparse
import json
from pathlib import Path

from analyze_small_routes import Cache
from inkling2_small_blocks import resident_bytes


def replay(trace, steps, actual, *, mode="stripe"):
    """Freeze post-prompt byte capacities and count first fills per device."""
    initial, routes = trace["initial"], trace["routes"]
    if len(initial) != 2 or not steps or len(routes) != steps * 48:
        raise ValueError("Incomplete Small continuation")
    if mode not in ("stripe", "peer-hits", "local"):
        raise ValueError("Invalid placement")
    caches = []
    seen = []
    for gpu, entries in enumerate(initial):
        if not entries:
            raise ValueError("Empty initial cache")
        cache = Cache(0, resident_bytes)
        for layer, expert in entries:
            if not (0 <= layer < 48 and 0 <= expert < 384) or (layer, expert) in cache.entries:
                raise ValueError("Invalid initial cache")
            cache.budget += resident_bytes(layer)
            cache.access((layer, expert))
        if mode != "stripe":
            # Match prefer_decode_layers without losing order within a half.
            for key in list(cache.entries):
                if int(key[0] >= 24) == gpu:
                    cache.entries.move_to_end(key)
        cache.miss_bytes = 0
        caches.append(cache)
        seen.append(set(cache.entries))
    measured = [0, 0]
    remote_layers = remote_rows = 0
    compulsory = critical = split = scalar = callback = upload_callback = 0
    for index, (layer, ids, uploaded, elapsed, fallback) in enumerate(routes):
        if (layer != index % 48 or len(ids) != 8 or ids != sorted(set(ids))
                or not 0 <= ids[0] <= ids[-1] < 384 or elapsed <= 0 or uploaded < 0
                or fallback not in (0, 8) or uploaded % resident_bytes(layer)):
            raise ValueError("Invalid Small route")
        measured[int(layer >= 24)] += uploaded
        scalar += fallback // 8
        callback += elapsed
        if uploaded:
            upload_callback += elapsed
        before = [cache.miss_bytes for cache in caches]
        split += len({i & 1 for i in ids}) == 2
        owner = int(layer >= 24)
        remote = 0
        for expert in ids:
            key = layer, expert
            gpu = expert & 1
            if mode != "stripe":
                # Favor local hits and fills. Only delegate peer-only hits.
                gpu = owner
                if (mode == "peer-hits" and key not in caches[owner].entries
                        and key in caches[1-owner].entries):
                    gpu = 1-owner
            remote += gpu != owner
            if key not in seen[gpu]:
                compulsory += resident_bytes(layer)
                seen[gpu].add(key)
            caches[gpu].access(key)
        remote_layers += remote > 0
        remote_rows += remote
        critical += max(c.miss_bytes - b for c, b in zip(caches, before))
    if actual != measured:
        raise ValueError("Callback uploads do not reconcile with runtime")
    return dict(steps=steps, measured=measured, initial_bytes=[c.budget for c in caches],
                uploads=[c.miss_bytes for c in caches], compulsory=compulsory,
                layer_max_sum=critical, mixed_parity_layers=split, scalar_layers=scalar,
                remote_layers=remote_layers, remote_rows=remote_rows, callback_ns=callback,
                uploading_callback_ns=upload_callback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "generation.json").read_text())
    if (report.get("expert_placement") != "prompt-even-odd-parallel"
            or report.get("continuation") != "scalar-layer-owner-v1"
            or report.get("layer_cut") != 24 or not report["runs"]):
        raise ValueError("Expected striped prompts and 24/24 decode")
    for i, run in enumerate(report["runs"]):
        if (not run.get("continuation_trace") or len(run["decode_seconds"]) != len(run["tokens"]) - 1
                or [t["gpu"] for t in run["decode_expert_tiers"]] != [0, 1]):
            raise ValueError("Missing or inconsistent continuation evidence")
        trace = json.loads((directory / f"continuation-{i}.json").read_text())
        actual = [t["expert_upload_bytes"] for t in run["decode_expert_tiers"]]
        for mode in ("local", "stripe", "peer-hits"):
            stats = replay(trace, len(run["tokens"]) - 1, actual, mode=mode)
            print(json.dumps(dict(run=i, mode=mode, decode_seconds=sum(run["decode_seconds"]), **stats)))


if __name__ == "__main__":
    main()
