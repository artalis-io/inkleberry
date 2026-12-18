#!/usr/bin/env python3
"""Compare Small target-to-MTP input mixes from two pinned text captures.

This checks sensitivity to target-state drift under the proposed visit-input
convention. It does not evaluate draft attention, output logits or acceptance.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_reference import HIDDEN, LAYERS, PIN, probes, read_row, validate_manifest

MTP_SHA256 = "3b265640ec84ba66e928a2844c4c022c94be731336b0f63755a20a247bfd2a36"
TAPS = [5, 11, 17, 23, 29, 35, 41, LAYERS]


def parameters(model):
    config = (model / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != PIN["sha256"]["config.json"]:
        raise ValueError("Wrong target configuration")
    cfg = json.loads(config)["mtp_config"]
    if cfg["target_layer_ids"] != TAPS or cfg["hidden_size"] != HIDDEN:
        raise ValueError("Unexpected MTP target layout")
    with (model / "mtp.safetensors").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != MTP_SHA256:
            raise ValueError("Wrong Small MTP checkpoint")
        source.seek(0)
        header = json.loads(source.read(int.from_bytes(source.read(8), "little")))
        base = source.tell()

        def bf16(name, shape):
            row = header[name]
            start, end = row["data_offsets"]
            if (row["dtype"], row["shape"], end - start) != ("BF16", shape, 2 * math.prod(shape)):
                raise ValueError(f"Unexpected MTP layout for {name}")
            source.seek(base + start)
            bits = struct.unpack(f"<{math.prod(shape)}H", source.read(end - start))
            return [struct.unpack("<f", struct.pack("<I", value << 16))[0] for value in bits]

        targets = [f"layers.{i}" for i in range(cfg["num_hidden_layers"])] + ["markov_head"]
        weights = bf16("fuse_weight", [len(targets), len(TAPS)])
        for i, target in enumerate(targets):
            row = weights[i * len(TAPS):(i + 1) * len(TAPS)]
            peak = max(row)
            values = [math.exp(x - peak) for x in row]
            total = math.fsum(values)
            yield (target, [x / total for x in values],
                   bf16(target + ".dflare_norm.weight", [HIDDEN]), cfg["rms_norm_eps"])


def mix(rows, alpha, norm, epsilon):
    hidden = [math.fsum(a * x for a, x in zip(alpha, channel, strict=True))
              for channel in zip(*rows, strict=True)]
    rms = math.sqrt(math.fsum(x * x for x in hidden) / HIDDEN + epsilon)
    return [x * w / rms for x, w in zip(hidden, norm, strict=True)]


def compare(model, reference, candidate):
    manifests = [json.loads((d / "manifest.json").read_text()) for d in (reference, candidate)]
    expected = manifests[0]
    if (expected.get("producer"), expected.get("transformer_revision"), expected.get("dtype")) != (
            "huggingface-transformers", PIN["transformers"], "float32"):
        raise ValueError("Expected the pinned FP32 reference capture")
    if validate_manifest(expected) != validate_manifest(manifests[1]):
        raise ValueError("Target expert selections differ")
    params = list(parameters(model))
    comparisons = []
    for probe in probes():
        # Visit N consumes the previous layer output. The last tap is post-norm.
        names = ["final" if i == LAYERS else f"layer-{i - 1:02d}" for i in TAPS]
        rows = [[read_row(d, probe, name, HIDDEN) for name in names] for d in (reference, candidate)]
        for target, alpha, norm, epsilon in params:
            left, right = [mix(taps, alpha, norm, epsilon) for taps in rows]
            error = [abs(a - b) for a, b in zip(left, right, strict=True)]
            rms = math.sqrt(math.fsum(x * x for x in error) / HIDDEN)
            comparisons.append(dict(probe=probe, target=target, rms=rms, max_abs=max(error),
                                    passed=rms <= 0.001 and max(error) <= 0.02))
    return dict(mtp_sha256=MTP_SHA256, taps=TAPS, rows=comparisons,
                passed=all(row["passed"] for row in comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    result = compare(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if result["passed"] else 1)
