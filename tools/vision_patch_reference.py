#!/usr/bin/env python3
"""Optional offline pinned CPU first-stage oracle. No downloads or CUDA use.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import sys
from vision_reference import digest, vision_key

ROOT = Path(__file__).resolve().parents[1]
CASES = [(1, 1, 3), (40, 40, 3), (41, 41, 3), (41, 39, 4), (9, 9, 4), (81, 41, 4), (641, 41, 3), (41, 641, 4)]


def pinned_inventory(path):
    inventory = json.loads(path.read_text())
    fixture = json.loads((ROOT / 'test/fixtures/vision-v0.json').read_text())
    h = hashlib.sha256()
    for item in inventory:
        h.update(json.dumps(item, sort_keys=True, separators=(',', ':')).encode())
    if len(inventory) != 422 or h.hexdigest() != fixture['projector']['vision_tensors_sha256']:
        raise ValueError('V0 tensor inventory pin mismatch')
    result = {item['name']: item for item in inventory}
    if len(result) != 422:
        raise ValueError('duplicate V0 tensor identity')
    return result


def canonical_pixels(torch,image):
    """Independent, already-qualified V0 transform shared with full vision probes."""
    height,width,channels=image.shape
    rows,cols=(height+39)//40,(width+39)//40
    y=torch.arange(height)[:,None,None];x=torch.arange(width)[None,:,None]
    rgb = image[:, :, :3]
    if channels == 4:
        alpha = image[:, :, 3:4]
        bg = torch.where(((x // 8 + y // 8) % 2) == 0, 204, 153)
        rgb = (rgb * alpha + bg * (255-alpha) + 127) // 255
    canvas = torch.full((rows * 40, cols * 40, 3), -1.0, dtype=torch.float32)
    canvas[:height, :width] = rgb.to(torch.float32)
    cells = ((canvas - 127.5) / 127.5).reshape(rows, 40, cols, 40, 3).permute(0, 2, 1, 3, 4).reshape(-1, 40, 40, 3)
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transformers-source', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--v0', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--composition-data', action='store_true', help='export independent positional/norm operands for composed checks')
    p.add_argument('--native-operands', type=Path, help='diagnostic same-input operator replay; never an end-to-end reference')
    a = p.parse_args()
    if a.composition_data and a.native_operands:
        p.error('composition operands require the original, unmodified reference inputs')
    if a.output.exists():
        p.error('preserve existing reference; output must be new')
    if sys.byteorder != 'little':
        p.error('little-endian reference required')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    pin = json.loads((ROOT / 'docs/design/vision-reference.json').read_text())
    source = a.transformers_source / 'src'
    for name, item in pin['reference_sources'].items():
        path = source / '/'.join(item['url'].split('/src/')[1].split('/')[:-1]) / name
        if digest(path) != item['sha256']:
            raise ValueError('reference source pin mismatch')
    for name, item in pin['checkpoint_metadata'].items():
        if digest(a.checkpoint / name) != item['sha256']:
            raise ValueError('checkpoint metadata mismatch')
    sys.path.insert(0, str(source))
    import torch
    from safetensors import safe_open
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionEmbeddings
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Inkling2VisionConfig(**json.loads((a.checkpoint / 'config.json').read_text())['vision_config'])
    if config.layer_norm_eps != 1e-5:
        raise ValueError('norm epsilon drift')
    expected = pinned_inventory(a.v0 / 'vision-tensors.json')
    roles = ['backbone.embeddings.class_embedding', 'backbone.embeddings.cls_position_embedding',
             'backbone.embeddings.patch_embedding.weight', 'backbone.embeddings.position_embedding',
             'backbone.ln_pre.weight', 'backbone.ln_pre.bias']
    weights, hashes = {}, []
    with safe_open(a.checkpoint / 'model-00001-of-00001.safetensors', framework='pt', device='cpu') as f:
        for role in roles:
            name = 'model.visual.' + role
            value = f.get_tensor(name)
            raw = value.view(torch.uint16).numpy().astype('<u2').tobytes()
            sha = hashlib.sha256(raw).hexdigest()
            if value.dtype != torch.bfloat16 or sha != expected[name]['sha256']:
                raise ValueError('frozen V0 weight mismatch')
            weights[vision_key(name)] = value
            hashes.append(sha)
    with torch.device('meta'):
        embeddings = Inkling2VisionEmbeddings(config)
        norm = torch.nn.LayerNorm(1024, eps=1e-5)
    embeddings.load_state_dict({k.removeprefix('embeddings.'): v for k, v in weights.items() if k.startswith('embeddings.')}, strict=True, assign=True)
    norm.load_state_dict({k.removeprefix('pre_layernorm.'): v for k, v in weights.items() if k.startswith('pre_layernorm.')}, strict=True, assign=True)
    embeddings.eval(); norm.eval()
    environment = dict(python=platform.python_version(), packages={name: importlib.metadata.version(name) for name in ['torch','numpy','safetensors']})
    if a.composition_data:
        frozen = json.loads((ROOT/'test/fixtures/vision-v0.json').read_text())['environment']
        if environment['python'] != frozen['python'] or any(value != frozen['packages'][name] for name,value in environment['packages'].items()):
            raise ValueError('composition oracle requires the frozen V0 Python/package versions')
    a.output.mkdir()
    receipt = dict(format_version=1, weight_sha256=hashes, dtype='BF16', device='CPU', threads=8, files={}, cases=8, mode='matched-operator-inputs' if a.native_operands else 'end-to-end', operand_sha256={}, environment=environment)
    if a.composition_data:
        receipt['composition'] = dict(format_version=1, identity='inkling2-vision-patch-compositional-v1')
        for role, name in [('pre_layernorm.weight', 'norm-weight.bf16'), ('pre_layernorm.bias', 'norm-bias.bf16')]:
            path = a.output / name
            path.write_bytes(weights[role].contiguous().view(torch.uint16).numpy().astype('<u2').tobytes())
            receipt['files'][name] = digest(path)
    with torch.inference_mode():
        for width, height, channels in CASES:
            rows, cols = (height + 39) // 40, (width + 39) // 40
            # Independent tensor operations implement the already-qualified V0 transform.
            y = torch.arange(height)[:, None, None]
            x = torch.arange(width)[None, :, None]
            c = torch.arange(channels)[None, None, :]
            image = ((17*x + 31*y + 79*c) % 256).to(torch.int64)
            cells = canonical_pixels(torch,image).to(torch.bfloat16)
            packed = cells.reshape(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1, 1200)
            projected = embeddings.patch_embedding(packed)
            grid = torch.tensor([[1, rows * 2, cols * 2]], dtype=torch.long)
            index = torch.arange(rows * cols * 4) + 1
            tag = f'{width}x{height}-c{channels}'
            if a.composition_data:
                from transformers.vision_utils import get_vision_interpolation_indices_and_weights
                indices, coefficients = get_vision_interpolation_indices_and_weights(
                    grid, num_grid_per_side=config.posemb_grid_size, mode='bilinear',
                    align_corners=False, spatial_merge_size=config.spatial_merge_size)
                positions = (embeddings.position_embedding(indices) * coefficients[:, :, None]).sum(1).to(torch.bfloat16)
                path = a.output / f'{tag}.positions.bf16'
                path.write_bytes(positions.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes())
                receipt['files'][path.name] = digest(path)
            if a.native_operands:
                import numpy as np
                def operand(stage, shape):
                    path = a.native_operands / f'{tag}.{stage}.bf16'
                    raw = path.read_bytes()
                    if len(raw) != shape[0] * shape[1] * 2:
                        raise ValueError('native operand shape mismatch')
                    receipt['operand_sha256'][path.name] = digest(path)
                    tensor = torch.from_numpy(np.frombuffer(raw, dtype='<u2').copy()).view(torch.bfloat16).reshape(shape)
                    if not torch.isfinite(tensor).all():
                        raise ValueError('nonfinite native operand')
                    return tensor
                native_projection = operand('projected', (rows*cols*4,1024))
                hook = embeddings.patch_embedding.register_forward_hook(lambda module, inputs, output: native_projection)
                try:
                    embedded = embeddings(cells, grid, index)
                finally:
                    hook.remove()
                normalized = norm(operand('embeddings', (rows*cols*4+1,1024)))
            else:
                embedded = embeddings(cells, grid, index)
                normalized = norm(embedded)
            oracle = packed.double() @ weights['embeddings.patch_embedding.weight'].double().T
            magnitude = packed.double().abs() @ weights['embeddings.patch_embedding.weight'].double().abs().T
            tag = f'{width}x{height}-c{channels}'
            for name, tensor in [('packed', packed), ('projected', projected), ('embeddings', embedded), ('normalized', normalized)]:
                file = a.output / f'{tag}.{name}.bf16'
                file.write_bytes(tensor.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes())
                receipt['files'][file.name] = digest(file)
            for name, tensor in [('dot-f64', oracle), ('abs-dot-f64', magnitude)]:
                file = a.output / f'{tag}.{name}.f64'
                file.write_bytes(tensor.contiguous().numpy().astype('<f8').tobytes())
                receipt['files'][file.name] = digest(file)
    (a.output / 'reference.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Pinned CPU vision first-stage reference: eight cases exported')


if __name__ == '__main__':
    main()
