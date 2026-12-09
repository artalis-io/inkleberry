#!/usr/bin/env python3
"""Optional pinned CPU vision oracle, never imported by inference/build targets.

Requires externally supplied Torch/TorchVision/Pillow/safetensors and the exact
Transformers source tree in docs/design/vision-reference.json. No downloads,
package installation, GPU access, codecs for customer files, or model remote code.
Output must be a NEW external directory; synthetic images only.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def vision_key(name):
    if not name.startswith('model.visual.'):
        raise ValueError('not a vision tensor')
    name = name.removeprefix('model.visual.')
    if name.startswith('proj_in.'):
        return name.replace('proj_in.', 'merger.linear_1.', 1)
    if name.startswith('proj_out.'):
        return name.replace('proj_out.', 'merger.linear_2.', 1)
    name = name.removeprefix('backbone.')
    if name == 'embeddings.position_embedding':
        return name + '.weight'
    for old, new in [('ln_pre.', 'pre_layernorm.'), ('.ln_1.', '.layernorm_before.'),
                     ('.ln_2.', '.layernorm_after.'), ('.ls_1.gamma', '.lambda_1'),
                     ('.ls_2.gamma', '.lambda_2'), ('.mlp.c_fc.', '.mlp.fc1.'),
                     ('.mlp.c_proj.', '.mlp.fc2.')]:
        name = name.replace(old, new)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transformers-source', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pixels-program', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8, choices=range(1, 17))
    a = p.parse_args()
    if a.output.exists():
        p.error('output already exists; preserve previous evidence')
    if sys.byteorder != 'little':
        p.error('oracle bridge currently requires little-endian host')
    pin = json.loads((ROOT / 'docs/design/vision-reference.json').read_text())
    source = a.transformers_source.resolve() / 'src'
    for basename, item in pin['reference_sources'].items():
        relative = item['url'].split('/src/', 1)[1]
        if digest(source / relative) != item['sha256']:
            p.error('reference source mismatch: ' + basename)
    for name, item in pin['checkpoint_metadata'].items():
        if digest(a.checkpoint / name) != item['sha256']:
            p.error('checkpoint metadata mismatch: ' + name)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    from PIL import Image
    from safetensors import safe_open
    import transformers
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
    if Path(transformers.__file__).resolve() != source / 'transformers/__init__.py':
        p.error('wrong Transformers import')
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True, exist_ok=False)
    processor = Inkling2ImageProcessor()
    receipt = dict(format_version=1, status='incomplete', device='cpu',
                   reference_pin=pin, exporter_sha256=digest(Path(__file__)),
                   python=platform.python_version(), threads=a.threads,
                   platform=platform.platform(), packages={}, preprocessing=[])
    for name in ['torch', 'torchvision', 'Pillow', 'numpy', 'safetensors',
                 'tokenizers', 'huggingface-hub']:
        receipt['packages'][name] = importlib.metadata.version(name)
    receipt['packages']['transformers'] = transformers.__version__
    selected = None
    # Tiny/odd/cell boundaries, checkerboard boundaries, alpha values and stride.
    for width, height, channels in [(1, 1, 3), (40, 40, 3), (41, 41, 3),
                                    (9, 9, 4), (41, 39, 4), (81, 41, 4)]:
        name = f'{width}x{height}-c{channels}'
        yy, xx, cc = np.indices((height, width, channels))
        pixels = ((xx * 17 + yy * 31 + cc * 79) % 256).astype(np.uint8)
        image = Image.fromarray(pixels)
        # Pass PIL object directly: the generic path/URL loader drops alpha.
        reference = processor(images=[image], return_tensors='pt')
        reference_pixels = reference['pixel_values'].contiguous()
        rows, cols = (height + 39) // 40, (width + 39) // 40
        if reference_pixels.shape != (rows * cols, 40, 40, 3):
            raise ValueError('reference pixel shape')
        if reference['image_grid_thw'].tolist() != [[1, rows, cols]]:
            raise ValueError('reference grid')
        stride = width * channels + 7
        raw = bytearray((height - 1) * stride + width * channels)
        for y in range(height):
            raw[y * stride:y * stride + width * channels] = pixels[y].tobytes()
        input_file = a.output / (name + '.pixels')
        native_file = a.output / (name + '.native.f32')
        ref_file = a.output / (name + '.reference.f32')
        input_file.write_bytes(raw)
        reference_pixels.numpy().astype('<f4').tofile(ref_file)
        subprocess.run([str(a.pixels_program.resolve()), str(width), str(height), str(channels),
                        str(stride), str(input_file), str(native_file)], check=True)
        native = np.fromfile(native_file, dtype='<f4').reshape(reference_pixels.shape)
        expected = reference_pixels.numpy()
        if not np.array_equal(native.view(np.uint32), expected.view(np.uint32)):
            raise ValueError(f'{name}: FP32 preprocessing mismatch, max {np.max(np.abs(native-expected))}')
        native_bf16 = torch.from_numpy(native).to(torch.bfloat16)
        ref_bf16 = reference_pixels.to(torch.bfloat16)
        if not torch.equal(native_bf16, ref_bf16):
            raise ValueError('BF16 conversion mismatch')
        bf16_file = a.output / (name + '.reference.bf16')
        bf16_file.write_bytes(ref_bf16.view(torch.uint16).numpy().astype('<u2').tobytes())
        receipt['preprocessing'].append(dict(case=name, width=width, height=height, channels=channels, tokens=rows*cols,
            grid=[1, rows, cols], input_sha256=digest(input_file),
            fp32_sha256=digest(ref_file), bf16_sha256=digest(bf16_file),
            bit_exact_fp32=True, reference_cast_bf16_agreement=True))
        if name == '41x41-c3':
            selected = reference
    config_data = json.loads((a.checkpoint / 'config.json').read_text())['vision_config']
    config = Inkling2VisionConfig(**config_data)
    config._attn_implementation = 'eager'
    # Meta construction avoids initializing hundreds of MB of random weights.
    with torch.device('meta'):
        model = Inkling2VisionModel(config)
    state, inventory = {}, []
    weight_hash = hashlib.sha256()
    for shard in sorted(a.checkpoint.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as f:
            for key in sorted(f.keys()):
                if not key.startswith('model.visual.'):
                    continue
                value = f.get_tensor(key)
                if value.dtype != torch.bfloat16:
                    raise ValueError('non-BF16 vision tensor')
                mapped = vision_key(key)
                if mapped in state:
                    raise ValueError('duplicate mapped vision tensor')
                state[mapped] = value
                value_hash = hashlib.sha256(value.view(torch.uint16).numpy().tobytes()).hexdigest()
                record = dict(name=key, mapped=mapped, shape=list(value.shape), sha256=value_hash)
                inventory.append(record)
                weight_hash.update(json.dumps(record, sort_keys=True, separators=(',', ':')).encode())
    if len(state) != 422:
        raise ValueError('vision inventory must contain exactly 422 tensors')
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    # Rotary frequencies are nonpersistent buffers initialized on meta; restore
    # them using the reference class on CPU, without changing its computation.
    model.rotary_emb = type(model.rotary_emb)(config)
    if any(v.device.type != 'cpu' for v in model.parameters()):
        raise ValueError('reference parameters not on CPU')
    started = time.monotonic()
    with torch.inference_mode():
        result = model(**selected)
        repeated = model(**selected)
    if not torch.equal(result.pooler_output, repeated.pooler_output):
        raise ValueError('projector export not reproducible')
    features = result.pooler_output.contiguous()
    if features.shape != (4, 2304) or not torch.isfinite(features).all():
        raise ValueError('invalid projector output')
    feature_file = a.output / 'projector-41x41-rgb.bf16'
    feature_file.write_bytes(features.to(torch.bfloat16).view(torch.uint16).numpy().astype('<u2').tobytes())
    receipt['projector'] = dict(shape=list(features.shape), dtype=str(features.dtype), repeat_bit_exact=True,
        sha256=digest(feature_file), file=feature_file.name, seconds=time.monotonic()-started,
        vision_tensors_sha256=weight_hash.hexdigest(), tensor_count=len(state),
        raw_weight_bytes=sum(v.numel()*v.element_size() for v in state.values()),
        attention='eager', synthetic_case='41x41-c3', decoder_handoff='NOT EXECUTED')
    receipt['status'] = 'CPU preprocessing and reference projector export passed; native handoff pending'
    (a.output / 'vision-tensors.json').write_text(json.dumps(inventory, indent=2) + '\n')
    (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ['status', 'preprocessing', 'projector']}, indent=2))


if __name__ == '__main__':
    main()
