#!/usr/bin/env python3
"""S-V0 offline Small vision inventory and deterministic CPU activation capture."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

from vision_reference import digest, vision_key

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads(Path(__file__).with_name('inkling2_small_reference.json').read_text())
VISION = json.loads((ROOT / 'docs/design/vision-reference.json').read_text())
PIXELS = json.loads((ROOT / 'test/fixtures/vision-v0.json').read_text())
SHARD = 'model-00024-of-00024.safetensors'
INDEX = 'model.safetensors.index.json'
PROCESSOR = 'b326f9a5d49c037c463045bec4d80229f5463048df7d6de95b597667888228ae'
HEADER = '3e23bd7c58c992269e81bc04a861fcac4b1d533020ca7d0f2216db275ba66e2b'
SIZE = 11884582916
WIDTH = 4608
PREFIX = 'model.visual.'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_inventory(header, index, specs):
    expected = {s['name']: s['shape'] for s in specs}
    actual = {k: v for k, v in header.items() if k.startswith(PREFIX)}
    locations = {k: v for k, v in index.items() if k.startswith(PREFIX)}
    require(len(specs) == len(expected) == 422 and actual.keys() == expected.keys(),
            'unexpected visual inventory')
    require(locations == dict.fromkeys(expected, SHARD), 'visual shard assignment')
    require(expected[PREFIX + 'proj_out.weight'] == [WIDTH, 4096], 'projector width')
    ranges = []
    for key, shape in expected.items():
        t = actual[key]
        require(t['dtype'] == 'BF16' and t['shape'] == shape, key)
        begin, end = t['data_offsets']
        size = 2
        for dim in shape:
            size *= dim
        require(0 <= begin < end <= SIZE - 56312 and end - begin == size, key)
        ranges.append((begin, end))
    ranges.sort()
    require(all(b <= c for (_, b), (c, _) in zip(ranges, ranges[1:])), 'visual overlap')
    total = sum(end - start for start, end in ranges)
    require(total == 655386624, 'visual payload size')
    return expected, total


def inventory(root, program, header_only):
    metadata = {'config.json': PIN['sha256']['config.json'], INDEX: PIN['sha256'][INDEX],
                'processor_config.json': PROCESSOR}
    for name, value in metadata.items():
        require(digest(root / name) == value, 'metadata pin: ' + name)
    config = json.loads((root / 'config.json').read_text())
    require(config['text_config']['hidden_size'] == WIDTH, 'decoder width')
    processor = json.loads((root / 'processor_config.json').read_text())
    require(processor['image_token'] == '<|unused_200054|>', 'image token')
    path = header_only or root / SHARD
    with path.open('rb') as f:
        raw = f.read(56312)
    require(sha(raw) == HEADER and struct.unpack('<Q', raw[:8]) == (56304,), 'header pin')
    header = json.loads(raw[8:])
    index = json.loads((root / INDEX).read_text())['weight_map']
    command = [str(program.resolve()), '--small']
    specs = json.loads(subprocess.check_output(command + ['--schema'], timeout=30))
    expected, total = validate_inventory(header, index, specs)
    receipt = dict(revision=PIN['revision'], metadata=metadata, header_sha256=HEADER,
                   shard=SHARD, tensors=len(expected), weight_bytes=total, width=WIDTH,
                   model_program_sha256=digest(program), shard_verified=False)
    if header_only:
        # Exercise the native binder without manufacturing any weight values.
        sys.path.insert(0, str(ROOT / 'test'))
        from ifn_test_files import sparse_resize, allocated_bytes
        with tempfile.TemporaryDirectory() as tmp:
            sparse = Path(tmp) / 'header.safetensors'
            with sparse.open('wb') as f:
                f.write(raw)
                sparse_resize(f, SIZE)
            require(allocated_bytes(sparse) < 1024 * 1024, 'sparse fixture materialized')
            subprocess.run(command + [str(sparse)], check=True, timeout=30)
        receipt['status'] = 'metadata only'
    else:
        require(path.stat().st_size == SIZE and digest(path) == PIN['sha256'][SHARD],
                'Small shard pin')
        subprocess.run(command + [str(path)], check=True, timeout=60)
        receipt.update(shard_verified=True, shard_sha256=PIN['sha256'][SHARD])
    return receipt, expected, config['vision_config'], processor['image_processor']


def stage_shape(number, cells):
    if 0 <= number <= 23:
        return (4 * cells + 1, 1024)
    if 24 <= number <= 26:
        return (cells, 4096)
    if number == 27:
        return (cells, WIDTH)
    raise ValueError('unknown stage')


def trace(torch, model, cells, grid):
    captures = {}
    hooks = []

    def hook(number):
        def save(module, args, output=None):
            value = args[0] if output is None else output
            require(number not in captures and value.dtype == torch.float32 and
                    tuple(value.shape) == stage_shape(number, cells.shape[0]) and
                    torch.isfinite(value).all().item(), f'invalid stage {number}')
            captures[number] = value.detach().contiguous().numpy().astype('<f4').tobytes()
        return save

    try:
        hooks.append(model.pre_layernorm.register_forward_hook(hook(0)))
        for i, layer in enumerate(model.layers):
            hooks.append(layer.register_forward_hook(hook(i + 1)))
        hooks.append(model.merger.register_forward_pre_hook(hook(24)))
        hooks.append(model.merger.linear_1.register_forward_hook(hook(25)))
        hooks.append(model.merger.linear_2.register_forward_pre_hook(hook(26)))
        result = model(cells, grid).pooler_output
        require(tuple(result.shape) == (cells.shape[0], WIDTH), 'projected row shape')
        hook(27)(None, (), result)
        require(set(captures) == set(range(28)), 'incomplete trace')
        return captures
    finally:
        for handle in hooks:
            handle.remove()


def export(a, receipt, specs, vision, processing):
    source = a.transformers_source.resolve() / 'src'
    for ref in VISION['reference_sources'].values():
        path = source / ref['url'].split('/src/', 1)[1]
        require(digest(path) == ref['sha256'], 'reference source: ' + path.name)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from safetensors import safe_open
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

    require(Path(transformers.__file__).resolve() == source / 'transformers/__init__.py',
            'wrong Transformers source')
    env = PIXELS['environment']
    require(sys.byteorder == 'little' and platform.python_version() == env['python'], 'host')
    for key, version in env['packages'].items():
        value = transformers.__version__ if key == 'transformers' else importlib.metadata.version(key)
        require(value == version, 'package: ' + key)
    torch.set_num_threads(env['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    require(vision.get('text_hidden_size', WIDTH) == WIDTH, 'vision output width')
    config = Inkling2VisionConfig(**dict(vision, text_hidden_size=WIDTH))
    config._attn_implementation = 'eager'
    with torch.device('meta'):
        model = Inkling2VisionModel(config)
    tensors = {}
    with safe_open(a.checkpoint / SHARD, framework='pt', device='cpu') as f:
        for name, shape in specs.items():
            value = f.get_tensor(name)
            require(value.dtype == torch.bfloat16 and list(value.shape) == shape, name)
            tensors[vision_key(name)] = value
    require(len(tensors) == 422, 'tensor mapping collision')
    model.load_state_dict(tensors, strict=True, assign=True)
    model.rotary_emb = type(model.rotary_emb)(config)
    model.float().eval()
    processor = Inkling2ImageProcessor.from_dict(processing)
    receipt.update(environment=env, transformers=VISION['transformers_revision'],
                   profile='small-vision-cpu-fp32-eager-v1', cases=[],
                   pixels_program_sha256=digest(a.pixels_program))
    policy = json.loads((ROOT / 'test/fixtures/vision-encoder-fp32-policy.json').read_text())
    require(digest(a.logo) == policy['public_logo_sha256'], 'logo pin')
    w, h, c = policy['cases'][policy['public_logo_case']]
    logo = dict(case='logo', width=w, height=h, channels=c)
    with torch.inference_mode():
        for case in PIXELS['cases'] + [logo]:
            w, h, c = (case[k] for k in ('width', 'height', 'channels'))
            name = case['case']
            if name == 'logo':
                with Image.open(a.logo) as image:
                    pixels = np.array(image.convert('RGB'))
                require(pixels.shape == (h, w, c), 'logo geometry')
            else:
                y, x, channel = np.indices((h, w, c))
                pixels = ((17*x + 31*y + 79*channel) % 256).astype(np.uint8)
            batch = processor(images=[Image.fromarray(pixels)], return_tensors='pt')
            cells, grid = batch['pixel_values'].contiguous(), batch['image_grid_thw']
            rows, cols = (h + 39) // 40, (w + 39) // 40
            require(grid.tolist() == [[1, rows, cols]] and
                    tuple(cells.shape) == (rows * cols, 40, 40, 3), 'processor geometry')
            stride = w*c + 7
            raw = bytes(7).join(row.tobytes() for row in pixels)
            src, dst = a.output / (name + '.pixels'), a.output / (name + '.canonical.f32')
            src.write_bytes(raw)
            subprocess.run([str(a.pixels_program.resolve()), str(w), str(h), str(c),
                            str(stride), str(src), str(dst)], check=True, timeout=60)
            require(dst.read_bytes() == cells.numpy().astype('<f4').tobytes(), 'C pixels: ' + name)
            bf16 = cells.bfloat16().view(torch.uint16).numpy().tobytes()
            if name != 'logo':
                require(sha(raw) == case['input_sha256'] and digest(dst) == case['fp32_sha256']
                        and sha(bf16) == case['bf16_sha256'], 'frozen pixels: ' + name)
            captures = trace(torch, model, cells, grid)
            require(captures == trace(torch, model, cells, grid), 'nonrepeatable trace: ' + name)
            files = {}
            for stage, data in sorted(captures.items()):
                path = a.output / f'{name}-stage-{stage:02}.f32'
                path.write_bytes(data)
                files[path.name] = sha(data)
            receipt['cases'].append(dict(name=name, grid=grid.tolist(), input_sha256=sha(raw),
                                         fp32_sha256=digest(dst), bf16_sha256=sha(bf16),
                                         files=files, repeat_bit_exact=True))
            print(name, rows * cols, 'cells, 28 repeatable stages', flush=True)
    receipt['status'] = 'CPU reference only'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'model-program', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    for key in ('header-only', 'transformers-source', 'pixels-program'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--logo', type=Path, default=ROOT / 'logo-small.png')
    a = parser.parse_args()
    if a.header_only and (a.transformers_source or a.pixels_program):
        parser.error('metadata mode cannot run the reference')
    if not a.header_only and not (a.transformers_source and a.pixels_program):
        parser.error('full capture needs --transformers-source and --pixels-program')
    if a.output.exists() or a.output.resolve().is_relative_to(ROOT):
        parser.error('use a new external evidence directory')
    receipt, specs, vision, processing = inventory(a.checkpoint, a.model_program, a.header_only)
    a.output.mkdir()
    receipt.update(format_version=1, exporter_sha256=digest(Path(__file__)))
    if not a.header_only:
        export(a, receipt, specs, vision, processing)
    (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(receipt['status'], receipt['tensors'], 'tensors,', receipt['weight_bytes'], 'bytes')


if __name__ == '__main__':
    main()
