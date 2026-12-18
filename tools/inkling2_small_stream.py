"""Load bounded checkpoint slices for the pinned upstream Small decoder."""

from contextlib import ExitStack
import json
from pathlib import Path
from types import MethodType


class Checkpoint:
    def __init__(self, path):
        from safetensors import safe_open

        self.path = path
        self.open = safe_open
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(self, name, *, dtype=None, expert=None):
        with self.open(self.path / self.index[name], framework="pt", device="cpu") as source:
            tensor = (source.get_tensor(name) if expert is None
                      else source.get_slice(name)[expert:expert + 1])
            # Own the selected bytes before closing the mapping. Retaining
            # one mapping per shard would accumulate process RSS over layers.
            return tensor.to(dtype=dtype or tensor.dtype, copy=True)


def stream_model(path, config, stack: ExitStack):
    import torch
    from transformers import Inkling2ForCausalLM
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import (
        Inkling2LoopDequantizeExperts, Inkling2UnpadVocab, Interleave,
        WeightConverter, WeightRenaming, rename_source_key,
    )

    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = Inkling2ForCausalLM(config)
    mapping = get_model_conversion_mapping(model)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    checkpoint = Checkpoint(path)
    expected = model.state_dict()
    sources = {}
    for raw in checkpoint.index:
        if not raw.startswith("model.llm.") or ".mlp.experts." in raw:
            continue
        key, conversion = rename_source_key(raw, renamings, converters)
        if key in sources or key not in expected or (conversion and key != "lm_head.weight"):
            raise RuntimeError(f"Unexpected dense weight mapping: {raw} -> {key}")
        sources[key] = raw
    required = {key for key in expected if ".mlp.experts." not in key}
    if set(sources) != required:
        raise RuntimeError(f"Dense mapping incomplete: {sorted(required - sources.keys())}")

    def materialize(module, prefix):
        weights = {}
        for local, value in module.state_dict().items():
            if ".experts." in local:
                continue
            key = prefix + local
            raw = sources[key]
            tensor = checkpoint.read(raw, dtype=torch.float32)
            if key == "lm_head.weight":
                tensor = Inkling2UnpadVocab().convert(
                    {raw: tensor}, [raw], [key], config=config, model=model, full_layer_name=key,
                )[key]
            if tensor.shape != value.shape:
                raise RuntimeError(f"Shape mismatch loading {raw}: {tensor.shape} != {value.shape}")
            weights[local] = tensor
        receipt = module.load_state_dict(weights, assign=True, strict=False)
        if receipt.unexpected_keys or any(".experts." not in k for k in receipt.missing_keys):
            raise RuntimeError(f"Layer load incomplete: {receipt}")

    def lazy_experts(experts, layer):
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        native_forward = experts.forward
        original_count = experts.num_experts
        gate_placeholder, down_placeholder = experts.gate_up_proj, experts.down_proj

        def forward(module, hidden, expert_ids, weights):
            ids = expert_ids.unique(sorted=True).tolist()
            local_ids = torch.searchsorted(torch.tensor(ids, dtype=expert_ids.dtype), expert_ids)
            shapers = (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj"))
            try:
                for bank, target in shapers:
                    raw = prefix + bank
                    names = [raw, raw + "_scale", raw + "_amax", raw + "_outer_scale_denominator"]
                    pieces = []
                    # One expert per dequantization operation, with upstream block
                    # conversion and ordering applied to both packed encodings.
                    for expert in ids:
                        payload = {
                            name: (checkpoint.read(name) if name.endswith("_denominator")
                                   else checkpoint.read(name, expert=expert))
                            for name in names if name in checkpoint.index
                        }
                        value = Inkling2LoopDequantizeExperts().convert(
                            payload, names, [target], model=module, full_layer_name=target,
                        )[target]
                        if target == "gate_up_proj":
                            value = Interleave(dim=1).convert({target: value}, [target], [target])[target]
                        pieces.append(value)
                    value = torch.cat(pieces)
                    if value.shape[1:] != getattr(module, target).shape[1:]:
                        raise RuntimeError(f"Unexpected expert projection shape: {raw}")
                    setattr(module, target, torch.nn.Parameter(value, requires_grad=False))
                module.num_experts = len(ids)
                return native_forward(hidden, local_ids, weights)
            finally:
                module.num_experts = original_count
                module.gate_up_proj = gate_placeholder
                module.down_proj = down_placeholder

        experts.forward = MethodType(forward, experts)

    def load_hook(prefix):
        def load(module, _input):
            materialize(module, prefix)
        return load

    def release(module, _input, _output):
        module.to("meta")

    for index, layer in enumerate(model.model.layers):
        lazy_experts(layer.mlp.experts, index)
        stack.callback(layer.register_forward_pre_hook(load_hook(f"model.layers.{index}.")).remove)
        stack.callback(layer.register_forward_hook(release, always_call=True).remove)
    for prefix in ("model.embed_tokens", "model.final_input", "model.norm", "lm_head"):
        module = model.get_submodule(prefix)
        stack.callback(module.register_forward_pre_hook(load_hook(prefix + ".")).remove)
        stack.callback(module.register_forward_hook(release, always_call=True).remove)
    return model
