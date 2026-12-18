#!/usr/bin/env python3
"""Independent FP32 Small MTP reference for pinned captures and live prompt replay.

PyTorch and safetensors are test-only. No model code is downloaded or imported.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from inkling2_small_mtp import MTP_SHA256, TAPS, parameters
from inkling2_small_reference import (
    HIDDEN, LAYERS, PIN, VOCAB, checkpoint_identity, read_row, validate_manifest,
)


def rotate(x, start, theta):
    width = x.shape[-1]
    inv = theta ** (-torch.arange(0, width, 2).float() / width)
    phase = torch.outer(torch.arange(start, start + len(x)).float(), inv)[:, None, :]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin()), -1)


def propose(weights, cfg, taps, anchor, embed, embed_norm, head):
    block = cfg["block_size"]
    dim = cfg["head_dim"]
    positions = len(taps)
    if not 0 < positions <= cfg["sliding_window_size"] - block:
        raise ValueError("Reference only covers short contexts without truncation")

    def norm(x, name):
        return F.rms_norm(x, (x.shape[-1],), weights[name + ".weight"].float(), cfg["rms_norm_eps"])

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"].float())

    anchor_row = F.rms_norm(embed[anchor].float(), (HIDDEN,), embed_norm, cfg["rms_norm_eps"])
    hidden = torch.cat((anchor_row[None], weights["mask_embed"].float().expand(block - 1, -1)))
    mixed = torch.einsum("mt,ptd->mpd", weights["fuse_weight"].float().softmax(-1), taps)
    observations = {}
    for i in range(cfg["num_hidden_layers"]):
        layer = f"layers.{i}."
        attn = layer + "self_attn."
        ctx = norm(mixed[i], layer + "dflare_norm")
        x = norm(hidden, layer + "input_layernorm")

        def heads(rows, projection):
            return linear(rows, attn + projection).view(len(rows), -1, dim)

        def positioned(rows, key, start):
            projected = heads(rows, key.replace("norm", "proj"))
            return rotate(norm(projected, attn + key), start, cfg["rope_theta"])

        q = positioned(x, "q_norm", positions)
        k = torch.cat((positioned(ctx, "k_norm_ctx", 0), positioned(x, "k_norm", positions)))
        v = torch.cat((heads(ctx, "v_proj_ctx"), heads(x, "v_proj")))
        groups = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
        scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(groups, 1)) / dim**0.5
        out = torch.einsum("hts,shd->thd", scores.softmax(-1), v.repeat_interleave(groups, 1))
        hidden = hidden + linear(out.flatten(1), attn + "o_proj")
        x = norm(hidden, layer + "post_attention_layernorm")
        mlp = layer + "mlp."
        gated = F.silu(linear(x, mlp + "gate_proj")) * linear(x, mlp + "up_proj")
        hidden = hidden + linear(gated, mlp + "down_proj")
        observations[f"layer-{i}"] = hidden
    rows = norm(hidden, "norm")[1:]
    context = norm(mixed[-1, -1], "markov_head.dflare_norm")
    state = torch.zeros(cfg["markov_rank"])
    previous = anchor
    proposals = []
    for index, row in enumerate(rows):
        token = weights["markov_head.markov_w1.weight"][previous].float()
        features = torch.cat((state, token, row, context))
        proj = linear(features, "markov_head.rnn_proj") + weights["markov_head.rnn_proj.bias"].float()
        gate, update, output = proj.chunk(3)
        state = torch.lerp(update.tanh(), state, gate.sigmoid())
        correction = linear(output.tanh(), "markov_head.hidden_out")
        correction += weights["markov_head.hidden_out.bias"].float()
        logits = F.linear(row + correction, head)
        observations[f"draft-{index}"] = logits
        previous = logits.argmax().item()
        proposals.append(previous)
    if any(not t.isfinite().all() for t in observations.values()):
        raise ValueError("Nonfinite draft state")
    return proposals, observations


@torch.inference_mode()
def capture(model, receipt, source, output, replay=False):
    identity = checkpoint_identity(model)
    if json.loads(receipt.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise ValueError("Target checkpoint identity mismatch")
    if not replay:
        manifest = json.loads((source / "manifest.json").read_text())
        validate_manifest(manifest)
        if (manifest.get("producer"), manifest.get("transformer_revision"), manifest.get("dtype")) != (
                "huggingface-transformers", PIN["transformers"], "float32"):
            raise ValueError("Expected the pinned Transformers capture")
    list(parameters(model))  # Verify the separate draft file before mapping its tensors.
    cfg = json.loads((model / "config.json").read_text())["mtp_config"]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def target(name):
        key = "model.llm." + name + ".weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    with safe_open(model / "mtp.safetensors", framework="pt", device="cpu") as f:
        weights = {k: f.get_tensor(k) for k in f.keys()}
    embed, embed_norm = target("embed"), target("embed_norm").float()
    head = target("unembed")[:VOCAB].float()
    if replay:
        report = json.loads((source / "verification.json").read_text())
        if report["target"] != PIN["revision"] or report["mtp"] != MTP_SHA256:
            raise ValueError("Unexpected verification checkpoint")
        results = []
        for run in report["runs"]:
            if run["mode"] != "verify" or run["case"] >= 2 or not run["blocks"]:
                continue
            path = source / f"prompt-{run['case']}.f32"
            length = len(run["prompt"])
            data = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)
            taps = data.view(length, len(TAPS), HIDDEN)
            proposals, _ = propose(weights, cfg, taps, run["tokens"][0], embed, embed_norm, head)
            if proposals != run["blocks"][0]["proposals"]:
                raise ValueError(f"Different proposals at length {length}")
            results.append(dict(length=length, proposals=proposals))
        if not results or checkpoint_identity(model) != identity:
            raise ValueError("Missing replay or changed checkpoint")
        output.mkdir()
        (output / "replay.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results))
        return
    output.mkdir()
    history, results = [], []
    # The two-token prefill fixture only captured its last row.
    for phase in ("prefill", "decode-1", "decode-2"):
        probe = "one_token_prompt." + phase
        history.append([read_row(source, probe, "final" if i == LAYERS else f"layer-{i-1:02d}", HIDDEN)
                        for i in TAPS])
        anchor = torch.tensor(read_row(source, probe, "logits", VOCAB)).argmax().item()
        proposals, states = propose(weights, cfg, torch.tensor(history), anchor, embed, embed_norm, head)
        for label, tensor in states.items():
            (output / f"{phase}.{label}.f32").write_bytes(tensor.contiguous().numpy().tobytes())
        results.append(dict(phase=phase, anchor=anchor, proposals=proposals))
    if checkpoint_identity(model) != identity:
        raise ValueError("Target changed during capture")
    record = dict(target=PIN["revision"], mtp=MTP_SHA256, torch=str(torch.__version__), results=results)
    (output / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "receipt", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true", help="Replay live prompt captures")
    torch.set_num_threads(4)
    capture(**vars(parser.parse_args()))
