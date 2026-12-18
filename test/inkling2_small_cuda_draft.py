#!/usr/bin/env python3
"""Check CUDA Small draft hidden states, raw logits and proposals against the FP32 block."""

import argparse
from array import array
from contextlib import ExitStack, contextmanager
import ctypes as C
import json
import math
from pathlib import Path
import sys

from inkling2_small_mtp import MTP_SHA256, TAPS, parameters
from inkling2_small_reference import (
    HIDDEN, LAYERS, PIN, VOCAB, checkpoint_identity, read_row, validate_manifest,
)
from inkling2_small_text import CudaProjections, Maps, PADDED_VOCAB, Shards

# Device pointers in the order of ifn_draft_model. Exact payloads and
# dimensions are pinned by the independent MTP and target hashes.
LAYER = ("dflare_norm", "input_layernorm", "post_attention_layernorm",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "self_attn.q_norm", "self_attn.k_norm", "self_attn.k_proj_ctx",
         "self_attn.v_proj_ctx", "self_attn.k_norm_ctx", "mlp.gate_proj",
         "mlp.up_proj", "mlp.down_proj")
HEAD = ("mask_embed", "norm.weight", "markov_head.dflare_norm.weight",
        "markov_head.markov_w1.weight", "markov_head.rnn_proj.weight",
        "markov_head.rnn_proj.bias", "markov_head.hidden_out.weight",
        "markov_head.hidden_out.bias")


def load(model, shards, maps, upload):
    path = model / "mtp.safetensors"
    with path.open("rb") as source:
        header = json.loads(source.read(int.from_bytes(source.read(8), "little")))
        offset = source.tell()
    names = [f"layers.{i}.{key}.weight" for i in range(5) for key in LAYER] + list(HEAD)
    pointers = []
    for name in names:
        spec = header[name]
        start, end = spec["data_offsets"]
        if spec["dtype"] != "BF16" or end - start != 2 * math.prod(spec["shape"]):
            raise ValueError(f"Bad draft tensor {name}")
        pointers.append(upload(maps.address(path, offset + start), end - start))
    pointers.append(upload(*shards.read(maps, "embed_norm.weight", "BF16", (HIDDEN,))))
    pointers.append(upload(*shards.read(maps, "unembed.weight", "BF16", (PADDED_VOCAB, HIDDEN))))
    return (C.c_void_p * 85)(*pointers)


def compare(values, path):
    with path.open("rb") as source:
        expected = array("f")
        expected.frombytes(source.read())
    if len(expected) != len(values):
        raise ValueError(f"Incorrect row length for {path.name}")
    errors = [abs(a - b) for a, b in zip(expected, values, strict=True)]
    rms = math.sqrt(math.fsum(e * e for e in errors) / len(errors))
    return dict(name=path.name, rms=rms, max_abs=max(errors), passed=rms <= .001 and max(errors) <= .02)


def expand_embedding(pointer):
    """Expand little-endian BF16 by copying the high halves of zeroed FP32 words."""
    source = (C.c_uint16 * HIDDEN).from_address(pointer)
    words = (C.c_uint32 * HIDDEN)()
    memoryview(words).cast("B").cast("H")[1::2] = memoryview(source).cast("B").cast("H")
    return words


@contextmanager
def proposer(model, shards, library, *, reuse=False, token_only=False):
    """Reuse only with the verifier's append-only, request-owned tap array."""
    if token_only and not reuse:
        raise ValueError("Token-only draft requires cached verification")
    alpha = (C.c_float * 48)(*(a for _, row, _, _ in parameters(model) for a in row))
    with ExitStack() as stack:
        maps = Maps(stack)
        device = CudaProjections(library, 0, stack)
        capture = device.lib.ifn_small_draft_capture
        capture.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 3 + [C.c_int] + [C.c_void_p] * 3

        def upload(pointer, length):
            result = C.c_void_p()
            device.check(device.lib.ifn_small_cuda_cache_upload(
                0, (C.c_void_p * 1)(pointer), (C.c_size_t * 1)(length), 1, C.byref(result)))
            stack.callback(device.free_router, result)
            return result.value

        weights = load(model, shards, maps, upload)

        previous, committed = None, 0
        if reuse:
            cache = C.c_void_p()
            if token_only:
                choose = device.lib.ifn_small_draft_token
                choose.argtypes = capture.argtypes[:6] + [C.POINTER(C.c_int), C.POINTER(C.c_void_p), C.c_int]
            step = device.lib.ifn_small_draft_step
            step.argtypes = capture.argtypes + [C.c_int, C.POINTER(C.c_void_p), C.c_int]
            stack.callback(lambda: device.free_router(cache) if cache.value else None)

        def predict(positions, history, anchor, count=7):
            nonlocal previous, committed
            if not 1 <= count <= 7 or (token_only and count != 1):
                raise ValueError("Invalid draft output count")
            pointer, _ = shards.read(maps, "embed.weight", "BF16", (PADDED_VOCAB, HIDDEN), anchor)
            embed = expand_embedding(pointer)
            states = None if token_only else ((C.c_float * (8 * HIDDEN)) * 5)()
            logits = None if token_only else ((C.c_float * VOCAB) * count)()
            ids = (C.c_int * count)()
            args = weights, positions, history, alpha, embed, anchor, states, logits, ids
            if reuse:
                if not isinstance(history, C.Array) or history._type_ is not C.c_float or len(history) < positions*8*HIDDEN:
                    raise ValueError("Incomplete committed tap storage")
                # Retain the array itself so a recycled address cannot match.
                start = committed // 8 * 8 if previous is history and committed < positions else 0
                previous, committed = None, 0
                if token_only:
                    device.check(choose(*args[:6], ids, C.byref(cache), start))
                else:
                    device.check(step(*args, count, C.byref(cache), start))
                previous, committed = history, positions
            elif count == 7:
                device.check(capture(*args))
            else:
                prefix = device.lib.ifn_small_draft_prefix
                prefix.argtypes = capture.argtypes + [C.c_int]
                device.check(prefix(*args, count))
            return states, logits, list(ids)

        yield predict


def run(model, receipt, source, reference, library):
    if sys.byteorder != "little":
        raise ValueError("Little-endian checkpoint required")
    identity = checkpoint_identity(model)
    if json.loads(receipt.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Unverified target checkpoint")
    validate_manifest(json.loads((source / "manifest.json").read_text()))
    ref = json.loads((reference / "manifest.json").read_text())
    phases = ["prefill", "decode-1", "decode-2"]
    if (ref["mtp"] != MTP_SHA256 or ref["target"] != PIN["revision"] or
            [r["phase"] for r in ref["results"]] != phases):
        raise ValueError("Incompatible MTP reference")
    rows, results = [], []
    with proposer(model, Shards(model), library) as predict:
        history = array("f")
        for i, record in enumerate(ref["results"]):
            phase = record["phase"]
            probe = "one_token_prompt." + phase
            for visit in TAPS:
                name = "final" if visit == LAYERS else f"layer-{visit-1:02d}"
                history.extend(read_row(source, probe, name, HIDDEN))
            target = read_row(source, probe, "logits", VOCAB)
            anchor = max(range(VOCAB), key=target.__getitem__)
            if anchor != record["anchor"]:
                raise ValueError("Different target token")
            states, logits, ids = predict(i + 1, history.buffer_info()[0], anchor)
            for count in range(1, 7):
                hidden, scores, tokens = predict(i + 1, history.buffer_info()[0], anchor, count)
                if (tokens != ids[:count] or bytes(hidden) != bytes(states) or
                        bytes(scores) != memoryview(logits).cast("B")[:C.sizeof(scores)]):
                    raise RuntimeError(f"Draft prefix drift in {phase} at length {count}")
            for label, tensors in (("layer", states), ("draft", logits)):
                for index, values in enumerate(tensors):
                    rows.append(compare(values, reference / f"{phase}.{label}-{index}.f32"))
            results.append(dict(phase=phase, proposals=list(ids), exact_prefixes=6,
                                passed=list(ids) == record["proposals"]))
    if checkpoint_identity(model) != identity:
        raise ValueError("Target changed during capture")
    return dict(rows=rows, results=results, passed=all(row["passed"] for row in rows + results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "receipt", "source", "reference", "library"):
        parser.add_argument(name, type=Path)
    report = run(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2, allow_nan=False))
    sys.exit(0 if report["passed"] else 1)
