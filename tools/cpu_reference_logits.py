#!/usr/bin/env python3
"""Compare scalar CPU text logits with the pinned Transformers FP32 CPU model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = "b62646bbda836d467060b7e3d64028202079b77d"
WEIGHTS_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
VOCAB = 200058
CASES = (([42, 127], 28), ([61], 90))
RMS_LIMIT = 0.02
MAX_LIMIT = 0.20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--transformers", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.transformers), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION or subprocess.check_output(
        ["git", "-C", str(args.transformers), "status", "--porcelain"]
    ):
        raise SystemExit("Use the clean pinned Transformers checkout")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Set HF_HUB_OFFLINE=1 and CUDA_VISIBLE_DEVICES=''")
    with (args.model / "model-00001-of-00001.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise SystemExit("Checkpoint SHA-256 mismatch")
    if sys.byteorder != "little":
        raise SystemExit("The captured logits require little-endian FP32")

    import torch
    import transformers
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    if not Path(transformers.__file__).resolve().is_relative_to(args.transformers.resolve()):
        raise SystemExit("PYTHONPATH must select the pinned Transformers source")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    payload = bytearray(args.native.read_bytes())
    if len(payload) != 4 * len(CASES) * 2 * VOCAB:
        raise SystemExit("Expected four complete vocabulary rows")
    native = torch.frombuffer(payload, dtype=torch.float32).reshape(-1, VOCAB)
    config = Inkling2LoopConfig.from_pretrained(args.model, local_files_only=True)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    model, receipt = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, config=config, dtype=torch.float32, local_files_only=True,
        trust_remote_code=False, use_kernels=False, attn_implementation="eager",
        experts_implementation="eager", output_loading_info=True,
    )
    if any(receipt.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise SystemExit(f"Incomplete reference load: {receipt}")
    model.eval()
    evidence = []
    with torch.inference_mode():
        for i, (prompt, teacher) in enumerate(CASES):
            prefill = model(input_ids=torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
            decode = model(input_ids=torch.tensor([[teacher]]), cache=prefill.cache,
                           use_cache=True, logits_to_keep=1)
            for j, (phase, output) in enumerate((("prefill", prefill), ("decode", decode))):
                expected = output.logits[0, -1].float()
                actual = native[2 * i + j]
                error = actual - expected
                evidence.append({
                    "prompt": prompt, "phase": phase, "native_top": int(actual.argmax()),
                    "reference_top": int(expected.argmax()), "rms": float(error.square().mean().sqrt()),
                    "max_abs": float(error.abs().max()), "finite": bool(torch.isfinite(error).all()),
                })
    passed = all(row["finite"] and row["native_top"] == row["reference_top"]
                 and row["rms"] <= RMS_LIMIT and row["max_abs"] <= MAX_LIMIT for row in evidence)
    print(json.dumps({"reference": REVISION, "torch": torch.__version__, "weights": WEIGHTS_SHA256,
                      "rms_limit": RMS_LIMIT, "max_limit": MAX_LIMIT, "passed": passed,
                      "comparisons": evidence}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
