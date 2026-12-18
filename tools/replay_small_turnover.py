#!/usr/bin/env python3
"""Replay changing independent Small prompts with fixed ownership and zero prefix reuse."""
import argparse
from collections import Counter
import json
from pathlib import Path

from inkling2_small_blocks import resident_bytes
from replay_small_admission import Slots
from replay_small_decode import LAYERS, STEPS, VECTOR, read_prompt, record, verify
from replay_small_placement import placement


def load(directory, reference):
    prompts = verify(directory, reference, count=28)
    if len(set(map(tuple, prompts))) != 28:
        raise ValueError("Expected disjoint turnover prompts")
    lanes = []
    for i in range(len(prompts)):
        prompt = read_prompt(directory / f"prompt-{i}.jsonl")
        with (directory / f"decode-{i}.bin").open("rb") as source:
            decode = [[record(source, step, layer)[0] for layer in range(LAYERS)]
                      for step in range(STEPS)]
        lanes.append(([ids for _, ids in prompt], decode))
    return lanes


def phase(caches, owners, steps, width, prompt, *, on_layer=None):
    """Serve width rows together per layer. Count all picks for popularity."""
    counters = Counter()
    histogram = Counter()
    for lanes in steps:
        if width < 1 or len(lanes) % width:
            raise ValueError("Invalid group width")
        for start in range(0, len(lanes), width):
            for layer, groups in enumerate(zip(*lanes[start:start+width], strict=True)):
                if on_layer is not None:
                    on_layer()
                picks = [e for group in groups for e in group]
                use = Counter(picks)
                histogram.update(use.values())
                size = resident_bytes(layer)
                counters["distinct_bytes"] += len(use)*size
                counters["requested_bytes"] += len(picks)*size
                partition = owners[layer]
                remote = sum(partition[e] != int(layer >= 24) for e in picks)
                if remote:
                    # All input rows cross, then one ordered contribution per remote pick.
                    counters["peer_bytes"] += (len(picks)//8 + remote)*VECTOR
                if prompt and caches[0].score:
                    picks = [e for i in range(0, len(picks), 512)
                             for e in dict.fromkeys(picks[i:i+512])]
                parts = [[], []]
                for e in picks:
                    parts[partition[e]].append(e)
                moved = [cache.group(layer, ids, prompt) if ids else 0
                         for cache, ids in zip(caches, parts, strict=True)]
                counters["gpu0"] += moved[0]
                counters["gpu1"] += moved[1]
                counters["critical"] += max(moved)
                counters["layers"] += 1
    return dict(counters, multiplicity=dict(histogram))


def replay(lanes, owners, budgets, policy, prefill_width, decode_width, *, cohort_size=4):
    if cohort_size not in (1, 4):
        raise ValueError("Expected solo or four-request replay")
    caches = [Slots(n, policy) for n in budgets]
    for start in range(0, len(lanes), cohort_size):
        cohort = lanes[start:start+cohort_size]
        if len(cohort) != cohort_size:
            raise ValueError("Incomplete turnover cohort")
        for cache in caches:
            cache.boundary()
        prompts, decode = zip(*cohort, strict=True)
        pre = phase(caches, owners, [prompts], prefill_width, True)
        dec = phase(caches, owners, zip(*decode, strict=True), decode_width, False)
        yield dict(cohort=start//cohort_size, prefill=pre, decode=dec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--vram-mib", nargs=2, type=int, default=[75776, 81920])
    parser.add_argument("--solo", action="store_true",
                        help="Complete each request before the next, testing layer-local admission")
    args = parser.parse_args()
    lanes = load(args.capture, args.reference)
    budgets = [n << 20 for n in args.vram_mib]
    plans = placement([])
    if args.solo:
        for policy in ("lru", "reset", "mru", "age"):
            rows = list(replay(lanes, plans["layer"], budgets, policy, 1, 1, cohort_size=1))
            print(json.dumps(dict(policy=policy, owners="layer", budgets=budgets,
                                  prefill_width=1, decode_width=1, cohort_size=1, rows=rows)), flush=True)
        return
    for policy in ("lru", "reset"):
        for name in ("layer", "stripe"):
            for pre, dec in ((1, 1), (1, 2), (1, 4), (2, 4), (4, 4)):
                rows = list(replay(lanes, plans[name], budgets, policy, pre, dec))
                print(json.dumps(dict(policy=policy, owners=name, budgets=budgets,
                                      prefill_width=pre, decode_width=dec, rows=rows)), flush=True)


if __name__ == "__main__":
    main()
