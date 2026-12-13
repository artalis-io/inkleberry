#!/usr/bin/env python3
"""Compare Small's native C MoE slice inside two pinned reference layers."""

import argparse
from contextlib import ExitStack
import ctypes as C
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_reference import HIDDEN, PIN, check_source, read_row, validate_manifest
from inkling2_small_stream import Checkpoint, stream_model


class View(C.Structure):
    _fields_ = ([(name, C.c_void_p) for name in ("weights", "scales", "amax")]
                + [(name, C.c_size_t) for name in
                   ("weight_bytes", "scale_bytes", "amax_bytes", "experts", "rows", "columns")]
                + [("denominator", C.c_float), ("nvfp4", C.c_bool)])


def compare(x, y):
    import torch

    delta = (x - y).abs()
    if not bool(torch.isfinite(delta).all()):
        raise RuntimeError("Nonfinite numerical comparison")
    return {"rms": float(delta.square().mean().sqrt()), "max_abs": float(delta.max())}


class NativeMoe:
    def __init__(self, checkpoint, library, layer, observer=None):
        self.checkpoint = checkpoint
        self.library = library
        self.prefix = f"model.llm.layers.{layer}.mlp."
        self.nvfp4 = layer < 40
        self.observer = observer

    def bank(self, bank, expert):
        stem = self.prefix + f"experts.{bank}_weight"
        weight = self.checkpoint.read(stem, expert=expert)
        scale = self.checkpoint.read(stem + "_scale", expert=expert)
        nvfp4 = self.nvfp4
        amax = self.checkpoint.read(stem + "_amax", expert=expert) if nvfp4 else None
        denominator = (self.checkpoint.read(stem + "_outer_scale_denominator").item()
                       if nvfp4 else 0.0)
        dimensions = (4608, 4608) if bank == "w13" else (4608, 2304)
        row = View(weight.data_ptr(), scale.data_ptr(), amax.data_ptr() if nvfp4 else None,
                   weight.nbytes, scale.nbytes, amax.nbytes if nvfp4 else 0,
                   1, *dimensions, denominator, nvfp4)
        return row, (weight, scale, amax)

    def forward(self, input):
        import torch

        router = self.checkpoint.read(self.prefix + "gate.weight")
        bias = self.checkpoint.read(self.prefix + "gate.bias")
        output = torch.zeros_like(input)
        for pos, activation in enumerate(input[0]):
            activation = activation.contiguous()
            logits = torch.empty(384, dtype=torch.float32)
            experts = (C.c_size_t * 8)()
            weights = torch.empty(8, dtype=torch.float32)
            status = self.library.ifn_small_probe_route(router.data_ptr(), bias.data_ptr(),
                                                        activation.data_ptr(), logits.data_ptr(),
                                                        C.addressof(experts), weights.data_ptr())
            if status:
                raise RuntimeError(f"Native router failed: {status}")
            order = sorted(range(8), key=experts.__getitem__)
            if self.observer:
                self.observer(pos, [experts[i] for i in order], logits, weights[order])
            for item in order:
                w13, owned13 = self.bank("w13", experts[item])
                w2, owned2 = self.bank("w2", experts[item])
                expert_out = torch.empty_like(activation)
                status = self.library.ifn_small_probe_expert(C.byref(w13), C.byref(w2),
                                                              activation.data_ptr(), expert_out.data_ptr())
                if status:
                    raise RuntimeError(f"Native expert failed: {status}")
                del owned13, owned2
                output[0, pos].add_(expert_out * weights[item])
        return output


def attention_probe(library, checkpoint, layer, index, hidden, blocks, kwargs):
    import torch

    observed = {}

    def record_inputs(_module, _positional, named):
        q = named["hidden_states"]
        observed["inputs"] = (q, named.get("key_hidden_states", q), named.get("value_hidden_states", q))

    def record(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if name == "output" else output
            observed[name] = tensor.detach().clone()
        return hook

    attention = layer.self_attn
    with ExitStack() as stack:
        stack.callback(attention.register_forward_pre_hook(record_inputs, with_kwargs=True).remove)
        stack.callback(attention.register_forward_hook(record("output")).remove)
        stack.callback(attention.k_proj.register_forward_hook(record("keys")).remove)
        stack.callback(attention.v_proj.register_forward_hook(record("values")).remove)
        layer(hidden, blocks, **kwargs)
    output, keys, values = native_attention(library, checkpoint, index, not attention.is_sliding,
                                            observed["inputs"])
    return dict(layer=index, kind="local" if attention.is_sliding else "global",
                output=compare(output, observed["output"]),
                keys=compare(keys, observed["keys"][0].transpose(0, 1).reshape(3, 1024)),
                values=compare(values, observed["values"][0].transpose(0, 1).reshape(3, 1024)))


def native_attention(library, checkpoint, index, dynamic, inputs):
    import torch

    prefix = f"model.llm.layers.{index}.attn."
    suffix = "static_w" if dynamic else "weight"
    fields = [
        "wq_du.weight", "wk_dv.weight", "wv_dv.weight", "wr_du.weight",
        "gate_attn.weight", "attn_sink_proj.weight", "wo_ud.weight", "q_l2_clip.scale",
        "rel_l2_clip.scale", "rel_logits_proj.proj", f"k_sconv.{suffix}", f"v_sconv.{suffix}",
    ]
    tensors = [checkpoint.read(prefix + name) for name in fields]
    if dynamic:
        tensors.extend(checkpoint.read(prefix + name)
                       for name in ("k_sconv.weight_proj", "v_sconv.weight_proj"))
    tap_shape = (4, 1024) if dynamic else (1024, 1, 4)
    shapes = [(6144, 4608), (1024, 4608), (1024, 4608), (768, 4608), (6144, 4608),
              (48, 4608), (4608, 6144), (48, 128), (48, 16), (16, 1024), tap_shape, tap_shape]
    if dynamic:
        shapes.extend([(32, 4608), (32, 4608)])
    if any(t.dtype != torch.bfloat16 or tuple(t.shape) != shape
           for t, shape in zip(tensors, shapes, strict=True)):
        raise RuntimeError("Unexpected Small attention weight dtype or shape")
    pointer_count = 14
    pointers = (C.c_void_p * pointer_count)(*[value.data_ptr() for value in tensors])
    inputs = [value.contiguous() for value in inputs]
    count = inputs[0].shape[1]
    if any(value.dtype != torch.float32 or tuple(value.shape) != (1, count, 4608)
           for value in inputs):
        raise RuntimeError("Expected one FP32 Small attention sequence")
    keys, values = (torch.empty((count, 1024), dtype=torch.float32) for _ in range(2))
    output = torch.empty_like(inputs[0])
    if library.ifn_small_probe_attention(pointers, *(value.data_ptr() for value in inputs),
                                         count, keys.data_ptr(), values.data_ptr(), output.data_ptr()):
        raise RuntimeError("Native Small attention failed")
    return output, keys, values


def probe(args):
    import torch
    import transformers
    from transformers import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        create_causal_mask, create_recurrent_attention_mask,
        create_sliding_window_causal_mask, get_relative_distance,
    )

    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set HF_HUB_OFFLINE=1 and CUDA_VISIBLE_DEVICES=''")
    check_source(args.transformers)
    if not Path(transformers.__file__).resolve().is_relative_to((args.transformers / "src").resolve()):
        raise RuntimeError("PYTHONPATH must select pinned Transformers")
    manifest = json.loads((args.capture / "manifest.json").read_text())
    reference_routes = validate_manifest(manifest)
    if (manifest.get("transformer_revision"), manifest.get("mode")) != (PIN["transformers"], "full-prefix"):
        raise RuntimeError("Expected the pinned full-prefix capture")
    config = Inkling2Config.from_pretrained(args.model, local_files_only=True).text_config
    if (config.hidden_size, config.moe_intermediate_size, config.n_routed_experts,
        config.num_experts_per_tok, config.routed_scaling_factor, config.mlp_gate_softcap,
        config.mlp_up_softcap) != (4608, 2304, 384, 8, 8.0, 4.0, 25.0):
        raise RuntimeError("Unexpected Small MoE geometry")
    library = C.CDLL(str(args.library.resolve()))
    if args.attention or args.all_native:
        library.ifn_small_probe_attention.argtypes = ([C.POINTER(C.c_void_p)] + [C.c_void_p] * 3 +
                                                       [C.c_size_t] + [C.c_void_p] * 3)
    if not args.attention:
        library.ifn_small_probe_route.argtypes = [C.c_void_p] * 6
        library.ifn_small_probe_expert.argtypes = [C.POINTER(View), C.POINTER(View), C.c_void_p, C.c_void_p]
    position_ids = torch.arange(3)[None, :]
    probes = [f"one_token_prompt.{phase}" for phase in ("prefill", "decode-1", "decode-2")]

    def rows(name):
        return torch.stack([torch.tensor(read_row(args.capture, key, name, HIDDEN))
                            for key in probes])[None, ...]

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    results = []
    with ExitStack() as stack, torch.inference_mode():
        model = stream_model(args.model, config, stack).eval()
        checkpoint = Checkpoint(args.model)
        if args.all_layers or args.all_native:
            return full_text(model, checkpoint, library, args, reference_routes)
        for index in ((0, 5) if args.attention else (0, 40)):
            layer = model.model.layers[index]
            hidden = rows("embedding" if index == 0 else f"layer-{index - 1:02d}")
            boundaries = [rows("embedding" if i == 0 else f"layer-{i - 1:02d}")
                          for i in range(0, index, config.n_layers_per_attn_res_block)]
            blocks = (torch.stack(boundaries, dim=-2) if boundaries else
                      hidden.new_zeros(*hidden.shape[:-1], 0, hidden.shape[-1]))
            masks = dict(config=config, inputs_embeds=hidden, attention_mask=None,
                         cache=None, position_ids=position_ids)
            attention = (create_sliding_window_causal_mask if layer.attention_type == "sliding_attention"
                         else create_causal_mask)
            kwargs = dict(attention_mask=attention(**masks), conv_mask=create_recurrent_attention_mask(**masks),
                          relative_distance=get_relative_distance(hidden, None,
                                                                  layer.attention_type == "sliding_attention"),
                          cache=None, position_ids=position_ids)
            if args.attention:
                results.append(attention_probe(library, checkpoint, layer, index, hidden, blocks, kwargs))
                continue
            oracle = layer(hidden, blocks, **kwargs)
            captured = rows(f"layer-{index:02d}")
            origin_error = compare(oracle, captured)
            if origin_error["max_abs"] > 1e-5:
                raise RuntimeError(f"Reference layer replay diverged at {index}: {origin_error}")
            route_rows = []

            def observe(pos, experts, logits, weights):
                expected = reference_routes[probes[pos]][f"{index:02d}"]
                if experts != expected:
                    raise RuntimeError(f"Native router selected {experts}; expected {expected}")

                def reference_values(name, count):
                    return torch.tensor(read_row(args.capture, probes[pos], f"{name}-{index:02d}", count))

                route_rows.append(dict(probe=probes[pos], experts=experts,
                                       router=compare(logits, reference_values("router", 384)),
                                       weights=compare(weights, reference_values("weights", 8))))

            native = NativeMoe(checkpoint, library, index, observe)
            layer.mlp.forward = native.forward
            actual = layer(hidden, blocks, **kwargs)
            error = compare(actual, oracle)
            results.append(dict(layer=index, precision="NVFP4" if native.nvfp4 else "MXFP8",
                                reference_replay=origin_error, layer_output=error, routing=route_rows))
    if args.attention:
        passed = all(row[item]["max_abs"] <= 0.001 and row[item]["rms"] <= 0.0001
                     for row in results for item in ("output", "keys", "values"))
        print(json.dumps(dict(passed=passed, layers=results), indent=2))
        return 0 if passed else 1
    passed = all(row["layer_output"]["rms"] <= 0.001 and row["layer_output"]["max_abs"] <= 0.02
                 and all(item["router"]["max_abs"] <= 0.001 and item["weights"]["max_abs"] <= 0.001
                         for item in row["routing"])
                 for row in results)
    print(json.dumps(dict(passed=passed, layers=results), indent=2))
    return 0 if passed else 1


def full_text(model, checkpoint, library, args, reference_routes):
    """Run the pinned Transformers text path with all routed MoE work in C."""
    import torch

    case = next(case for case in PIN["cases"] if case["name"] == "one_token_prompt")
    probes = [f'{case["name"]}.{phase}' for phase in ("prefill", "decode-1", "decode-2")]
    differences = []
    errors = []

    def observation(index):
        def observe(pos, experts, logits, weights):
            key = probes[pos]
            expected = reference_routes[key][f"{index:02d}"]
            if experts != expected:
                differences.append(dict(probe=key, layer=index, expected=expected, actual=experts))
                return
            for name, actual in (("router", logits), ("weights", weights)):
                reference = torch.tensor(read_row(args.capture, key, f"{name}-{index:02d}", actual.numel()))
                errors.append(dict(probe=key, layer=index, kind=name, **compare(actual, reference)))
        return observe

    def hidden_hook(index):
        def observe(_module, _inputs, output):
            for key, actual in zip(probes, output[0], strict=True):
                reference = torch.tensor(read_row(args.capture, key, f"layer-{index:02d}", HIDDEN))
                errors.append(dict(probe=key, layer=index, kind="hidden", **compare(actual, reference)))
        return observe

    def attention_forward(index, dynamic):
        def forward(hidden_states, key_hidden_states=None, value_hidden_states=None, **_kwargs):
            key = hidden_states if key_hidden_states is None else key_hidden_states
            value = hidden_states if value_hidden_states is None else value_hidden_states
            result, _, _ = native_attention(library, checkpoint, index, dynamic,
                                             (hidden_states, key, value))
            return result, None
        return forward

    for index, layer in enumerate(model.model.layers):
        layer.mlp.forward = NativeMoe(checkpoint, library, index, observation(index)).forward
        if args.all_native:
            layer.self_attn.forward = attention_forward(index, not layer.self_attn.is_sliding)
        layer.register_forward_hook(hidden_hook(index))
    ids = torch.tensor([case["prompt"] + case["continuation"]])
    output = model(input_ids=ids, use_cache=False)
    logits = []
    for key, actual in zip(probes, output.logits[0], strict=True):
        reference = torch.tensor(read_row(args.capture, key, "logits", actual.numel()))
        logits.append(dict(probe=key, reference_top=int(reference.argmax()), actual_top=int(actual.argmax()),
                           **compare(actual, reference)))
    passed = not differences and all(item["max_abs"] <= 0.02 and item["rms"] <= 0.001
                                     for item in errors + logits)
    passed &= all(item["reference_top"] == item["actual_top"] for item in logits)
    print(json.dumps(dict(passed=passed, native_attention=args.all_native, expert_differences=differences, intermediate=errors,
                          logits=logits), indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("model", "transformers", "capture", "library"):
        parser.add_argument(argument, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--all-layers", action="store_true")
    modes.add_argument("--attention", action="store_true")
    modes.add_argument("--all-native", action="store_true", help="Replace attention and MoE in the reference harness")
    sys.exit(probe(parser.parse_args()))
