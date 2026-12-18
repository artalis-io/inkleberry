"""Sample original Small expert payloads. Estimate independent stream coding costs."""
from collections import Counter
from replay_small_stages import account, pair_inputs, replay, resident_bytes
import json
from math import log2
from pathlib import Path
import random
import argparse
import zlib


def sample(root, trace):
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    misses = Counter((layer, e) for stage in trace["gpus"]
                     for layer, _, absent in stage["visits"] for e in absent)
    rng = random.Random(885)
    for layer in range(48):
        hot = sorted(range(384), key=lambda e: (-misses[layer, e], e))[:4]
        if not misses[layer, hot[-1]]:
            raise ValueError("Insufficient missed banks")
        for proj in ("w13", "w2"):
            for scale in ("", "_scale"):
                name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight{scale}"
                path = root / files[name]
                with path.open("rb") as f:
                    if path not in headers:
                        n = int.from_bytes(f.read(8), "little")
                        if not 0 < n <= 100_000_000:
                            raise ValueError("Invalid header")
                        headers[path] = n+8, json.loads(f.read(n))
                    base, header = headers[path]
                    row = header[name]
                    start, end = row["data_offsets"]
                    size = (end-start)//384
                    if (row["shape"][0] != 384 or size * 384 != end-start or size < 65536
                            or row["dtype"] not in ("U8", "F8_E4M3")):
                        raise ValueError("Unexpected tensor")
                    for label, ids in (("miss", hot), ("uniform", rng.sample(range(384), 4))):
                        for e in ids:
                            f.seek(base + start + size*e + rng.randrange(size//65536)*65536)
                            data = f.read(65536)
                            if len(data) != 65536:
                                raise ValueError("Short read")
                            counts = Counter(data)
                            entropy = sum(n*log2(len(data)/n) for n in counts.values())
                            compressed = zlib.compress(data, 1)
                            if zlib.decompress(compressed) != data:
                                raise ValueError("Roundtrip failed")
                            yield [label, layer, proj+scale, e, size, entropy/(8*len(data)),
                                   min(1, len(compressed)/len(data))]


def ratios(rows, label, column):
    result = []
    for first, last in ((0, 40), (40, 48)):
        selected = [r for r in rows if r[0] == label and first <= r[1] < last]
        total = sum(r[4] for r in selected)
        if total != 4 * (last-first) * resident_bytes(first):
            raise ValueError("Incomplete sampled bank bytes")
        result.append(sum(r[4]*r[column] for r in selected) / total)
    return result


def estimate(trace, run, steps, arms):
    width = len(run["lanes"])
    _, _, seeds = pair_inputs(trace, run, steps)
    results = []
    for gpu, stage in enumerate(trace["gpus"]):
        stats = account(stage, gpu, run["decode_expert_tiers"][gpu], steps*width)
        costs = {}
        for name, factors in arms.items():
            def packed(layer):
                return round(resident_bytes(layer) * factors[layer >= 40])

            wire = (stats["uploaded"] - stats["mx"]) * factors[0] + stats["mx"] * factors[1]
            moved = replay(stage, seeds[gpu], bank_size=packed)["upload"]
            costs[name] = dict(wire_bytes=wire, cache_and_wire_bytes=moved)
        results.append(costs)
    return dict(transitions=steps*width, gpus=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("wide_trace", type=Path)
    parser.add_argument("other_traces", type=Path, nargs="*")
    args = parser.parse_args()
    samples = list(sample(args.checkpoint, json.loads((args.wide_trace / "routes1.json").read_text())))
    estimates = {label: {"entropy": ratios(samples, label, 5), "zlib": ratios(samples, label, 6)}
                 for label in ("miss", "uniform")}
    print(json.dumps(dict(samples=len(samples), ratios=estimates, zlib=zlib.ZLIB_RUNTIME_VERSION)))
    for directory in [args.wide_trace, *args.other_traces]:
        panel = json.loads((directory / "protected/pair8192/interleaved.json").read_text())
        for i, record in enumerate(panel["runs"][1:], 1):
            routes = json.loads((directory / f"routes{i}.json").read_text())
            report = estimate(routes, record, panel["generate"]-1, {"raw": [1, 1], **estimates["miss"]})
            print(json.dumps(dict(trace=directory.name, cohort=i, **report)))
