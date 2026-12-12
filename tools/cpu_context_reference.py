#!/usr/bin/env python3
"""Capture or compare FP32 reference rows around the CPU sliding-window boundary."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from cpu_reference_logits import MAX_LIMIT, REVISION, RMS_LIMIT, VOCAB, WEIGHTS_SHA256

PROBES = (range(1022, 1029), range(16, 19))


def capture(args):
    import torch
    import transformers
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    revision = subprocess.check_output(
        ["git", "-C", str(args.transformers), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION or subprocess.check_output(
        ["git", "-C", str(args.transformers), "status", "--porcelain"]
    ):
        raise SystemExit("Use the clean pinned Transformers checkout")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Set HF_HUB_OFFLINE=1 and CUDA_VISIBLE_DEVICES=''")
    if not Path(transformers.__file__).resolve().is_relative_to(args.transformers.resolve()):
        raise SystemExit("PYTHONPATH must select pinned Transformers")
    with (args.model / "model-00001-of-00001.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise SystemExit("Checkpoint SHA-256 mismatch")
    ids = list(map(int, args.tokens.read_text().split()))
    lanes = (ids[:1029], ids[1029:])
    if len(ids) != 1048 or any(not 0 <= token < VOCAB for token in ids):
        raise SystemExit("Invalid qualification fixture")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = Inkling2LoopConfig.from_pretrained(args.model, local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    model, receipt = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, config=cfg, dtype=torch.float32, local_files_only=True,
        trust_remote_code=False, use_kernels=False, attn_implementation="eager",
        experts_implementation="eager", output_loading_info=True,
    )
    if any(receipt.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise SystemExit(f"Incomplete reference load: {receipt}")
    model.eval()
    with args.output.open("xb") as target, torch.inference_mode():
        for lane, (tokens, probes) in enumerate(zip(lanes, PROBES)):
            cache, start = None, 0
            for pos in probes:
                # The first probe builds real prompt state in bounded chunks.
                while start <= pos:
                    end = min(start + 128, pos + 1)
                    out = model(input_ids=torch.tensor([tokens[start:end]]), cache=cache,
                                use_cache=True, logits_to_keep=1)
                    cache, start = out.cache, end
                values = out.logits[0, -1].float()
                if len(values) != VOCAB or not bool(torch.isfinite(values).all()):
                    raise SystemExit("Invalid reference logits")
                target.write(values.numpy().tobytes())
                print(f"reference lane {lane} position {pos} greedy {int(values.argmax())}", flush=True)
    return 0


def compare(args):
    ref = args.reference.read_bytes()
    native = args.native.read_bytes()
    peer = args.peer.read_bytes() if args.peer else None
    expected_size = sum(map(len, PROBES)) * VOCAB * 4
    if len(ref) != expected_size or len(native) != expected_size or (
        peer is not None and len(peer) != expected_size
    ):
        raise SystemExit("Expected ten full vocabulary rows from each execution mode")
    bitwise_peer = native == peer if peer is not None else None
    a, b = array("f"), array("f")
    a.frombytes(ref)
    b.frombytes(native)
    evidence = []
    for row, (lane, pos) in enumerate((i, p) for i, probes in enumerate(PROBES) for p in probes):
        x = a[row * VOCAB:(row + 1) * VOCAB]
        y = b[row * VOCAB:(row + 1) * VOCAB]
        errors = [abs(u - v) for u, v in zip(x, y)]
        reference_top = max(range(VOCAB), key=x.__getitem__)
        native_top = max(range(VOCAB), key=y.__getitem__)
        rms, maximum = math.sqrt(math.fsum(e * e for e in errors) / VOCAB), max(errors)
        evidence.append(dict(lane=lane, position=pos, reference_top=reference_top,
                             native_top=native_top, rms=rms, max_abs=maximum,
                             passed=math.isfinite(rms) and rms <= RMS_LIMIT and maximum <= MAX_LIMIT
                             and reference_top == native_top))
    passed = bitwise_peer is not False and all(row["passed"] for row in evidence)
    print(json.dumps(dict(reference=REVISION, weights=WEIGHTS_SHA256, rms_limit=RMS_LIMIT,
                          max_limit=MAX_LIMIT, bitwise_peer=bitwise_peer, passed=passed,
                          probes=evidence), indent=2))
    return 0 if passed else 1


def main():
    if sys.byteorder != "little":
        raise SystemExit("Capture format requires little-endian FP32")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collector = modes.add_parser("capture")
    for name in ("model", "transformers", "tokens", "output"):
        collector.add_argument(f"--{name}", type=Path, required=True)
    collector.add_argument("--threads", type=int, default=8, choices=range(1, 17))
    verifier = modes.add_parser("compare")
    verifier.add_argument("--reference", type=Path, required=True)
    verifier.add_argument("--native", "--singleton", type=Path, required=True)
    verifier.add_argument("--peer", "--cohort", type=Path)
    args = parser.parse_args()
    return capture(args) if args.mode == "capture" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
