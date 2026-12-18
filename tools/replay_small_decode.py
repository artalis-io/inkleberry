#!/usr/bin/env python3
"""Build a layer-major Small expert replay from eight independent greedy runs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import struct

from inkling2_small_blocks import resident_bytes
from inkling2_small_reference import PROVENANCE
from analyze_small_routes import Cache
from replay_small_placement import placement


HEADER = struct.Struct("<I8i8f")
VECTOR = 4608*4
RECORD = HEADER.size + 2*VECTOR
STEPS = 127
LAYERS = 48


def record(source, step, layer):
    source.seek((step*LAYERS + layer)*RECORD)
    data = source.read(RECORD)
    if len(data) != RECORD:
        raise ValueError("Short expert record")
    index, *values = HEADER.unpack_from(data)
    ids, weights = values[:8], values[8:]
    if (index != layer or ids != sorted(set(ids)) or not 0 <= ids[0] <= ids[-1] < 384 or
            not all(math.isfinite(x) and x >= 0 for x in weights)):
        raise ValueError("Invalid decode routing")
    return ids, data[4:HEADER.size], data[HEADER.size:-VECTOR], data[-VECTOR:]


def verify(directory, reference, count=4):
    report, control = [json.loads((d/"generation.json").read_text()) for d in (directory, reference)]
    for item in (report, control):
        if (any(item.get(k) != v for k, v in PROVENANCE.items()) or item["generate"] != STEPS+1
                or item["profile"] != "cpu-avx2-fp32-v1" or item["layer_cut"] != 24):
            raise ValueError("Unexpected decoder identity or settings")
    if (report["prompts"] != control["prompts"] or len(report["prompts"]) != count
            or len(report["runs"]) != count or any(len(p) != 128 for p in report["prompts"])):
        raise ValueError(f"Expected {count} matching 128-token inputs")
    for i, (run, baseline) in enumerate(zip(report["runs"], control["runs"], strict=True)):
        if (not run["decode_capture"] or len(run["tokens"]) != STEPS+1
                or run["tokens"] != baseline["tokens"] or len(run["logits_sha256"]) != 64
                or run["logits_sha256"] != baseline["logits_sha256"]):
            raise ValueError("Independent decode reference mismatch")
        if (directory/f"decode-{i}.bin").stat().st_size != RECORD*STEPS*LAYERS:
            raise ValueError("Incomplete decode trace")
    return report["prompts"]


def read_prompt(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != LAYERS:
        raise ValueError("Incomplete prefill")
    for layer, (index, ids) in enumerate(records):
        if (layer != index or len(ids) != 128*8 or any(type(i) is not int or i not in range(384) for i in ids)
                or any(ids[j:j+8] != sorted(set(ids[j:j+8])) for j in range(0, len(ids), 8))):
            raise ValueError("Invalid prompt routing")
    return records


def traffic(prompts, steps, owners, budgets):
    """Serial prefills, then lockstep decode on the same pair of payload LRUs."""
    caches = [Cache(n, resident_bytes) for n in budgets]

    def demand(layer, picks):
        for expert in picks:
            caches[owners[layer][expert]].access((layer, expert))
        if any((layer, e) not in caches[owners[layer][e]].entries for e in set(picks)):
            raise ValueError("Insufficient active set budget")

    def prefill():
        start = sum(c.miss_bytes for c in caches)
        for prompt in prompts:
            for layer, ids in prompt:
                demand(layer, ids)
        return sum(c.miss_bytes for c in caches) - start

    first = prefill()
    cold = []
    for layers in steps:
        start = sum(c.miss_bytes for c in caches)
        for layer, lanes in enumerate(layers):
            demand(layer, [e for lane in lanes for e in lane])
        cold.append(sum(c.miss_bytes for c in caches) - start)
    repeat = prefill()
    union = selected = critical = peer = 0
    misses = []
    for layers in steps:
        start = sum(c.miss_bytes for c in caches)
        for layer, lanes in enumerate(layers):
            picks = [e for lane in lanes for e in lane]
            union += len(set(picks))
            selected += len(picks)
            before = [c.miss_bytes for c in caches]
            demand(layer, picks)
            critical += max(c.miss_bytes-b for c, b in zip(caches, before))
            remote = sum(owners[layer][e] != int(layer >= 24) for e in picks)
            if remote:
                peer += (len(lanes)+remote)*VECTOR
        misses.append(sum(c.miss_bytes for c in caches) - start)
    return dict(prefill_upload=first, repeat_prefill=repeat, cold_uploads=cold, picks=selected, distinct=union, uploads=misses,
                max_link_sum=critical, peer=peer)


def build(pairs, out, budgets):
    ordered = [verify(d, ref) for d, ref in pairs]
    prompts = [p for group in zip(*ordered, strict=True) for p in group]
    if len({tuple(p) for p in prompts}) != 8:
        raise ValueError("Eight distinct prompts required")
    # Interleave the development and holdout sets, keeping their own order.
    lanes = [(d, i) for i in range(4) for d, _ in pairs]
    prefix = [read_prompt(d/f"prompt-{i}.jsonl") for d, i in lanes]
    steps = [[] for _ in range(STEPS)]
    out.mkdir(mode=0o700)
    with ExitStack() as stack:
        sources = [stack.enter_context((d/f"decode-{i}.bin").open("rb")) for d, i in lanes]
        capture = stack.enter_context((out/"experts.bin").open("xb"))
        route = stack.enter_context((out/"routes.txt").open("x"))
        for layer in range(LAYERS):
            for step in range(STEPS):
                rows = [record(f, step, layer) for f in sources]
                steps[step].append([row[0] for row in rows])
                print(layer, *(e for ids, *_ in rows for e in ids), file=route)
                capture.write(struct.pack("<II", layer, len(rows)))
                for part in (2, 1, 3):
                    for row in rows:
                        capture.write(row[part])
    result = dict(budgets=budgets, prompts=[hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts])
    plans = placement([])
    for name in ("layer", "stripe"):
        result[name] = {}
        for batch in (1, 2, 4, 8):
            panel = []
            for start in range(0, 8, batch):
                active = [[lanes[start:start+batch] for lanes in layers] for layers in steps]
                panel.append(traffic(prefix[start:start+batch], active, plans[name], budgets))
            result[name][batch] = panel
    (out/"traffic.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "dev_ref", "held", "held_ref", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--vram-mib", nargs=2, type=int, default=[75776, 81920])
    args = parser.parse_args()
    build([(args.dev, args.dev_ref), (args.held, args.held_ref)], args.out, [n << 20 for n in args.vram_mib])
