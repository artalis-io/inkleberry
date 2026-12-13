#!/usr/bin/env python3
"""Capture or compare pinned teacher-forced Inkling 2 Small text states."""

import argparse
from array import array
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

PIN = json.loads(Path(__file__).with_suffix(".json").read_text())
LAYERS, HIDDEN, EXPERTS, TOP_K, VOCAB = 48, 4608, 384, 8, 200058
SCHEMA = 1
# Dequantized FP32 weights alone are approximately 2.16 TiB.
MIN_AVAILABLE_BYTES = 5 * 2**39
PROVENANCE = {key: PIN[key] for key in ("checkpoint", "revision", "sha256", "cases")}


def probe_steps(case):
    prompt = case["prompt"]
    yield "prefill", prompt
    for index, token in enumerate(case["continuation"], 1):
        yield f"decode-{index}", [token]


def probes():
    for case in PIN["cases"]:
        for phase, _ in probe_steps(case):
            yield f'{case["name"]}.{phase}'


def layout():
    for probe in probes():
        yield probe, "embedding", HIDDEN
        for layer in range(LAYERS):
            yield probe, f"layer-{layer:02d}", HIDDEN
            yield probe, f"router-{layer:02d}", EXPERTS
            yield probe, f"weights-{layer:02d}", TOP_K
        yield probe, "final", HIDDEN
        yield probe, "logits", VOCAB


def host_memory():
    with Path("/proc/meminfo").open() as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Could not read Linux available memory")


def require_memory():
    available = host_memory()
    if available < MIN_AVAILABLE_BYTES:
        raise RuntimeError(
            f"Reference FP32 capture requires {MIN_AVAILABLE_BYTES / 2**40:.2f} TiB "
            f"available RAM. This host has {available / 2**40:.2f} TiB."
        )


def check_files(model, *, hashes, throughput_mib=0):
    for name, sha256 in PIN["sha256"].items():
        with (model / name).open("rb") as source:
            size = PIN["shard_sizes"].get(name)
            if size is not None and os.fstat(source.fileno()).st_size != size:
                raise RuntimeError(f"Checkpoint shard size mismatch: {name}")
            if not hashes and size is not None:
                continue
            if throughput_mib and size is not None:
                digest = hashlib.sha256()
                start, bytes_read = time.monotonic(), 0
                while chunk := source.read(8 * 2**20):
                    digest.update(chunk)
                    bytes_read += len(chunk)
                    time.sleep(max(0, bytes_read / (throughput_mib * 2**20)
                                   - (time.monotonic() - start)))
                actual = digest.hexdigest()
                print(f"Hashed {name}", flush=True)
            else:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != sha256:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch: {name}")


def checkpoint_identity(model):
    identity = {}
    for name in PIN["sha256"]:
        st = (model / name).stat()
        identity[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return identity


def verify(args):
    before = checkpoint_identity(args.model)
    check_files(args.model, hashes=True, throughput_mib=args.throughput_mib)
    if checkpoint_identity(args.model) != before:
        raise RuntimeError("Checkpoint changed during verification")
    record = dict(sha256=PIN["sha256"], files=before)
    # A reader waiting for this receipt sees either no result or complete JSON.
    temp = args.receipt.with_suffix(args.receipt.suffix + ".tmp")
    with temp.open("x") as target:
        json.dump(record, target)
    os.link(temp, args.receipt)
    temp.unlink()


def check_source(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN["transformers"] or git("status", "--porcelain"):
        raise RuntimeError("Use the clean pinned Transformers checkout")


def save_row(output, probe, name, tensor, size):
    row = tensor.detach().reshape(-1).cpu().float().contiguous()
    if row.numel() != size:
        raise RuntimeError(f"Unexpected size for {probe}.{name}: {row.numel()}")
    with (output / f"{probe}.{name}.f32").open("xb") as target:
        target.write(row.numpy().tobytes())


def capture(args, stack):
    if sys.byteorder != "little":
        raise RuntimeError("Capture requires a little-endian host")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set HF_HUB_OFFLINE=1 and CUDA_VISIBLE_DEVICES=''")
    if not 1 <= args.threads <= 32:
        raise RuntimeError("Select 1–32 CPU threads")
    if args.output.exists():
        raise RuntimeError("Output directory already exists")
    if args.streamed:
        if host_memory() < 24 * 2**30:
            raise RuntimeError("The streamed capture requires 24 GiB available RAM")
    else:
        require_memory()
    check_source(args.transformers)
    identity = checkpoint_identity(args.model)
    check_files(args.model, hashes=not args.streamed)

    import torch
    import transformers
    from transformers import Inkling2Config, Inkling2ForConditionalGeneration

    if not Path(transformers.__file__).resolve().is_relative_to(
        (args.transformers / "src").resolve()
    ):
        raise RuntimeError("PYTHONPATH must select the pinned Transformers source")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = Inkling2Config.from_pretrained(args.model, local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    if args.streamed:
        from inkling2_small_stream import stream_model
        model = stream_model(args.model, cfg.text_config, stack)
        text = model.model
    else:
        model, receipt = Inkling2ForConditionalGeneration.from_pretrained(
            args.model, config=cfg, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, use_kernels=False, attn_implementation="eager",
            experts_implementation="eager", output_loading_info=True,
        )
        if any(receipt.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete reference load: {receipt}")
        text = model.model.language_model
    model.eval()
    if len(text.layers) != LAYERS:
        raise RuntimeError("Unexpected decoder geometry")

    args.output.mkdir()
    handles = []
    observed = {}
    routes = {}

    def record(name):
        def hook(_module, _inputs, output):
            if name in observed:
                raise RuntimeError(f"Duplicate observation: {name}")
            observed[name] = output[0].detach().cpu().clone()
        return hook

    def router(layer):
        def hook(_module, _inputs, output):
            logits, weights, ids = output
            key = f"{layer:02d}"
            if key in routes:
                raise RuntimeError(f"Duplicate router observation: {key}")
            selected = ids.detach().cpu().tolist()
            order = ids.argsort(dim=1)
            routes[key] = [sorted(row) for row in selected]
            observed[f"router-{key}"] = logits.detach().cpu().clone()
            observed[f"weights-{key}"] = weights.gather(1, order).detach().cpu()
        return hook

    handles.append(text.embed_tokens.register_forward_hook(record("embedding")))
    handles.append(text.norm.register_forward_hook(record("final")))
    for index, layer in enumerate(text.layers):
        handles.append(layer.register_forward_hook(record(f"layer-{index:02d}")))
        handles.append(layer.mlp.gate.register_forward_hook(router(index)))

    experts = {}
    try:
        with torch.inference_mode():
            def run(ids, cache, cached):
                observed.clear()
                routes.clear()
                output = model(input_ids=torch.tensor([ids]), cache=cache,
                               use_cache=cached, logits_to_keep=0)
                observed["logits"] = output.logits[0]
                return output.cache

            def emit(probe, position):
                for current, name, size in layout():
                    if current == probe:
                        save_row(args.output, probe, name, observed[name][position], size)
                experts[probe] = {key: ids[position] for key, ids in routes.items()}
                print(f"{probe}: top token {int(observed['logits'][position].argmax())}", flush=True)

            for case in PIN["cases"]:
                cache = None
                if args.mode == "full-prefix":
                    run(case["prompt"] + case["continuation"], cache, False)
                position = -1
                for phase, ids in probe_steps(case):
                    position += len(ids)
                    probe = f'{case["name"]}.{phase}'
                    if args.mode == "cached":
                        cache = run(ids, cache, True)
                        emit(probe, -1)
                    else:
                        emit(probe, position)
    finally:
        for handle in handles:
            handle.remove()
    if args.streamed:
        if args.hash_receipt:
            deadline = time.monotonic() + 900
            while not args.hash_receipt.exists() and time.monotonic() < deadline:
                time.sleep(2)
            receipt = json.loads(args.hash_receipt.read_text())
            if receipt != dict(sha256=PIN["sha256"], files=identity):
                raise RuntimeError("Verification receipt does not match the captured checkpoint")
        else:
            check_files(args.model, hashes=True)
    if checkpoint_identity(args.model) != identity:
        raise RuntimeError("Checkpoint changed during capture")
    manifest = dict(PROVENANCE, schema_version=SCHEMA, experts=experts,
                    producer="huggingface-transformers", transformer_revision=PIN["transformers"],
                    torch=str(torch.__version__), mode=args.mode, dtype="float32",
                    threads=args.threads, residency="streamed" if args.streamed else "eager")
    validate_manifest(manifest)
    with (args.output / "manifest.json").open("x") as target:
        json.dump(manifest, target, indent=2)
        target.write("\n")


def validate_manifest(manifest):
    for key, value in dict(PROVENANCE, schema_version=SCHEMA).items():
        if manifest.get(key) != value:
            raise RuntimeError(f"Capture manifest mismatch: {key}")
    routes = manifest.get("experts")
    if not isinstance(routes, dict) or set(routes) != set(probes()):
        raise RuntimeError("Missing or unexpected routing probes")
    required = {f"{layer:02d}" for layer in range(LAYERS)}
    for probe, layers in routes.items():
        if not isinstance(layers, dict) or set(layers) != required:
            raise RuntimeError(f"Missing or unexpected routing layers for {probe}")
        for ids in layers.values():
            if not isinstance(ids, list) or len(ids) != TOP_K or any(
                type(i) is not int or not 0 <= i < EXPERTS for i in ids
            ) or sorted(set(ids)) != ids:
                raise RuntimeError(f"Invalid expert set for {probe}")
    return routes


def read_row(directory, probe, name, size):
    with (directory / f"{probe}.{name}.f32").open("rb") as source:
        data = source.read(4 * size + 1)
    if len(data) != 4 * size:
        raise RuntimeError(f"Malformed row: {probe}.{name}")
    row = array("f")
    row.frombytes(data)
    if sys.byteorder != "little":
        row.byteswap()
    if not all(map(math.isfinite, row)):
        raise RuntimeError(f"Nonfinite row: {probe}.{name}")
    return row


def top(row):
    first, second = sorted(range(len(row)), key=row.__getitem__, reverse=True)[:2]
    return first, row[first] - row[second]


def compare(args):
    reference, candidate = [json.loads((d / "manifest.json").read_text())
                            for d in (args.reference, args.candidate)]
    ref_ids, got_ids = [validate_manifest(m) for m in (reference, candidate)]
    if (reference.get("producer"), reference.get("transformer_revision"), reference.get("dtype")) != (
        "huggingface-transformers", PIN["transformers"], "float32"
    ):
        raise RuntimeError("Expected the pinned FP32 reference capture")

    differences = []
    rows = []
    for probe, name, size in layout():
        x, y = [read_row(d, probe, name, size) for d in (args.reference, args.candidate)]
        if name.startswith("router-"):
            layer = name.removeprefix("router-")
            a, b = ref_ids[probe][layer], got_ids[probe][layer]
            if a != b:
                differences.append(dict(probe=probe, layer=layer, reference=a, candidate=b))
        err = [a - b for a, b in zip(x, y)]
        max_abs = max(map(abs, err))
        rms = math.sqrt(math.fsum(e * e for e in err) / size)
        passed = max_abs <= args.max_abs and rms <= args.rms
        if name.startswith("weights-"):
            # Mixture weights are comparable only for identical expert sets.
            layer = name.removeprefix("weights-")
            passed &= ref_ids[probe][layer] == got_ids[probe][layer]
        row = dict(probe=probe, name=name, rms=rms, max_abs=max_abs, passed=passed)
        if name == "logits":
            ref_top, margin = top(x)
            got_top, _ = top(y)
            row.update(reference_top=ref_top, candidate_top=got_top, reference_margin=margin,
                       passed=passed and ref_top == got_top)
        rows.append(row)
    passed = not differences and all(row["passed"] for row in rows)
    print(json.dumps(dict(passed=passed, limits=dict(rms=args.rms, max_abs=args.max_abs),
                          routing_differences=differences, rows=rows), indent=2))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("model", type=Path)
    check.add_argument("--hash-shards", action="store_true")
    pin = commands.add_parser("verify")
    pin.add_argument("model", type=Path)
    pin.add_argument("receipt", type=Path)
    pin.add_argument("--throughput-mib", type=int, default=768)
    get = commands.add_parser("capture")
    get.add_argument("model", type=Path)
    get.add_argument("transformers", type=Path)
    get.add_argument("output", type=Path)
    get.add_argument("--threads", type=int, default=4)
    get.add_argument("--streamed", action="store_true")
    get.add_argument("--hash-receipt", type=Path)
    get.add_argument("--mode", choices=("cached", "full-prefix"), default="cached")
    comp = commands.add_parser("compare")
    comp.add_argument("reference", type=Path)
    comp.add_argument("candidate", type=Path)
    comp.add_argument("--rms", type=float, required=True)
    comp.add_argument("--max-abs", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            check_files(args.model, hashes=args.hash_shards)
            print("Verified checkpoint" if args.hash_shards else "Metadata and all 24 shard sizes matched.", flush=True)
            require_memory()
        elif args.command == "verify":
            if args.throughput_mib < 0:
                parser.error("--throughput-mib must be nonnegative")
            verify(args)
        elif args.command == "capture":
            if args.hash_receipt is not None and not args.streamed:
                parser.error("--hash-receipt requires --streamed")
            with ExitStack() as stack:
                capture(args, stack)
        else:
            if any(not math.isfinite(x) or x < 0 for x in (args.rms, args.max_abs)):
                parser.error("Error thresholds must be finite and nonnegative")
            return compare(args)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as err:
        print(err, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
