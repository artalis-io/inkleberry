# SPDX-License-Identifier: Apache-2.0
"""Offline, single-worker Mistral capture. Launch through tools/run_cuda_smoke.py."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = '16916ca8d880553d3fa46e40715654c1b6d2f2c3'
TOKENS = (1, 42, 17, 42, 2047)


def install(model, *, tokens=TOKENS):
    # This closure runs in the isolated worker after all warmup calls.
    import torch

    if hasattr(model, '_ifn_capture'):
        raise RuntimeError('capture already active')
    records = []
    forced = tokens[1:]

    def intercept(module, inputs, output):
        if len(records) >= len(tokens) or tuple(output.shape) != (1, 262144):
            raise ValueError('unexpected logits batch')
        actual = output.detach().float().cpu()
        if not torch.isfinite(actual).all():
            raise ValueError('nonfinite logits')
        records.append(actual.numpy().astype('<f4').tobytes())
        if len(records) <= len(forced):
            choice = torch.full_like(output, -torch.inf)
            choice[0, forced[len(records)-1]] = 0
            return choice
        return output

    decoder = getattr(model, 'language_model', model)
    model._ifn_capture = records, len(tokens), decoder.logits_processor.register_forward_hook(intercept)
    return type(model).__name__


def collect(model):
    records, length, handle = model._ifn_capture
    handle.remove()
    del model._ifn_capture
    if len(records) != length:
        raise ValueError('incomplete capture')
    return b''.join(records)


def install_blocks(model, *, positions=5):
    import torch

    if hasattr(model, '_ifn_blocks'):
        raise RuntimeError('block capture already active')
    layers = getattr(model, 'language_model', model).model.layers
    if len(layers) != 40:
        raise ValueError('unexpected block count')
    records = []
    handles = []

    def observe(index):
        def hook(module, inputs, output):
            if index != len(records) % 40 or len(records) >= positions*40:
                raise ValueError('unexpected block sequence')
            if not isinstance(output, tuple) or len(output) != 2:
                raise ValueError('unexpected decoder output')
            row = output[0]
            if tuple(row.shape) != (1, 9216) or row.dtype != torch.bfloat16:
                raise ValueError('unexpected residual layout')
            snapshot = row.detach().float().cpu()
            if not torch.isfinite(snapshot).all():
                raise ValueError('nonfinite residual')
            records.append(snapshot.numpy().astype('<f4').tobytes())
        return hook

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(observe(index)))
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    model._ifn_blocks = records, positions, handles
    return len(handles)


def collect_blocks(model):
    records, positions, handles = model._ifn_blocks
    for handle in handles:
        handle.remove()
    del model._ifn_blocks
    if len(records) != positions*40:
        raise ValueError('incomplete block capture')
    return b''.join(records)


def install_routes(model, *, positions, blocks):
    """Observe actual logical IDs before expert remapping. Never replace a live callback."""
    import torch

    if hasattr(model, '_ifn_routes'):
        raise RuntimeError('router capture already active')
    layers = getattr(model, 'language_model', model).model.layers
    if len(layers) != 40 or len(blocks) != 28:
        raise ValueError('unexpected router topology')
    handles, routers, records = [], [], []

    def observe(block, bias):
        def gate(module, inputs, output):
            if (len(records) >= positions*28 or blocks[len(records) % 28] != block or
                    (records and len(records[-1]) != 3)):
                raise ValueError('unexpected router sequence')
            if not isinstance(output, tuple) or len(output) != 2:
                raise ValueError('unexpected gate result')
            logits = output[0]
            if tuple(logits.shape) != (1, 512) or logits.dtype != torch.float32:
                raise ValueError('unexpected gate layout')
            records.append([logits.detach().cpu().clone(), bias.detach().cpu().clone()])

        def selected(ids):
            if (not records or len(records[-1]) != 2 or blocks[(len(records)-1) % 28] != block or
                    tuple(ids.shape) != (1, 10) or ids.dtype not in (torch.int32, torch.int64)):
                raise ValueError('unexpected logical expert IDs')
            records[-1].append(ids.detach().cpu().clone())
        return gate, selected

    try:
        for index in blocks:
            mlp = layers[index].mlp
            router = mlp.experts.router
            if router.capture_fn is not None:
                raise RuntimeError('router callback already active')
            bias = mlp.router_biases
            if tuple(bias.shape) != (512,) or bias.dtype != torch.float32:
                raise ValueError('unexpected router bias')
            gate, selected = observe(index, bias)
            handles.append(mlp.gate.register_forward_hook(gate))
            router.set_capture_fn(selected)
            routers.append(router)
    except Exception:
        for handle in handles:
            handle.remove()
        for router in routers:
            router.set_capture_fn(None)
        raise
    model._ifn_routes = records, positions, handles, routers
    return len(routers)


def collect_routes(model):
    records, positions, handles, routers = model._ifn_routes
    for handle in handles:
        handle.remove()
    for router in routers:
        router.set_capture_fn(None)
    del model._ifn_routes
    if len(records) != positions*28 or any(len(row) != 3 for row in records):
        raise ValueError('incomplete router capture')
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_topk
    return pack_routes(records, sigmoid_bias_topk, 'cuda')


def pack_routes(records, select, device):
    """Reconstruct weights only when replay reproduces every observed logical ID."""
    import torch

    choices, rows = [], []
    for logits, bias, actual in records:
        if not (torch.isfinite(logits).all() and torch.isfinite(bias).all() and
                actual.min() >= 0 and actual.max() < 512 and actual.unique().numel() == 10):
            raise ValueError('invalid router operands')
        weights, ids = select(logits.to(device), bias.to(device), 10, 3.16, 'score')
        if not torch.equal(ids.cpu(), actual):
            raise ValueError('replayed expert order differs from observed IDs')
        if (tuple(weights.shape) != (1, 10) or weights.dtype != torch.float32 or
                not torch.isfinite(weights).all()):
            raise ValueError('invalid replay weights')
        choices.append(actual.numpy().astype('<i4').tobytes())
        row = torch.cat((logits[0], bias, weights.detach().cpu()[0]))
        rows.append(row.numpy().astype('<f4').tobytes())
    return b''.join(choices), b''.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='new private directory')
    parser.add_argument('--blocks', action='store_true',
                        help='repeat with block taps and require identical logits')
    parser.add_argument('--router-detail', action='store_true',
                        help='with --blocks, observe logical expert IDs and replay weights')
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument('--literal', action='store_true', help='five unframed France prompt IDs')
    extent.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    args = parser.parse_args()
    if args.router_detail and not args.blocks:
        parser.error('--router-detail requires --blocks')
    tokens = TOKENS
    if args.turns or args.literal:
        from nano_real import LITERAL_TOKENS, TURN_TOKENS
        tokens = LITERAL_TOKENS if args.literal else TURN_TOKENS
    positions = len(tokens)
    hook = partial(install, tokens=tokens)
    gpu = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
        parser.error('use the repository single-GPU idle guard')
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
    from mistral_inventory import inventory
    evidence = inventory(args.checkpoint, full=True)
    import torch
    import vllm
    repo = Path(vllm.__file__).resolve().parents[1]
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if rev != REVISION or subprocess.call(['git', 'diff', '--quiet', 'HEAD', '--', 'vllm'], cwd=repo):
        raise ValueError('expected unmodified pinned editable Mistral source')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() not in (
            (9, 0), (10, 0), (10, 3)):
        raise ValueError('unsupported official packed MoE device')
    args.output.mkdir(mode=0o700)
    options = dict(config_format='mistral', load_format='mistral', tokenizer_mode='mistral',
                   dtype='bfloat16', max_model_len=8192, max_num_seqs=1, tensor_parallel_size=1,
                   enable_prefix_caching=False, enforce_eager=True, seed=0, speculative_config=None)
    engine = vllm.LLM(model=str(args.checkpoint.resolve()), **options)
    names = engine.apply_model(hook)
    if len(names) != 1:
        raise ValueError('expected one model')
    params = vllm.SamplingParams(temperature=0, max_tokens=positions, ignore_eos=True, detokenize=False)
    response, = engine.generate([dict(prompt_token_ids=[tokens[0]])], params, use_tqdm=False)
    data, = engine.apply_model(collect)
    sampled = list(response.outputs[0].token_ids)
    if (list(response.prompt_token_ids) != [tokens[0]] or len(sampled) != positions or
            sampled[:-1] != list(tokens[1:]) or len(data) != positions*262144*4):
        raise ValueError('teacher forcing failed')
    import numpy as np
    if sampled[-1] != int(np.frombuffer(data, '<f4').reshape(positions, -1)[-1].argmax()):
        raise ValueError('unexpected final greedy decision')
    driver = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).strip()
    meta = dict(driver=driver, checkpoint=evidence, vllm=rev, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=gpu, name=torch.cuda.get_device_name(), model=names[0], options=options,
                inputs=tokens, last=sampled[-1], sha256=hashlib.sha256(data).hexdigest())
    (args.output/'logits.f32').write_bytes(data)
    if args.blocks:
        taps = partial(install_blocks, positions=positions)
        if engine.apply_model(taps) != [40] or engine.apply_model(hook) != names:
            raise ValueError('unexpected capture workers')
        if args.router_detail:
            from mistral_layout import PATTERN
            mixers = [i for i, kind in enumerate(PATTERN) if kind in 'M*']
            routed = tuple(j for j, i in enumerate(mixers) if PATTERN[i+1:i+2] == 'E')
            route_taps = partial(install_routes, positions=positions, blocks=routed)
            if engine.apply_model(route_taps) != [28]:
                raise ValueError('unexpected router workers')
        tapped, = engine.generate([dict(prompt_token_ids=[tokens[0]])], params, use_tqdm=False)
        replay, = engine.apply_model(collect)
        blocks, = engine.apply_model(collect_blocks)
        if (list(tapped.prompt_token_ids) != [tokens[0]] or
                list(tapped.outputs[0].token_ids) != sampled or data != replay or
                len(blocks) != positions*40*9216*4):
            raise ValueError('instrumented trajectory changed')
        meta['blocks'] = dict(shape=[positions, 40, 9216], dtype='<f4',
                              sha256=hashlib.sha256(blocks).hexdigest())
        (args.output/'blocks.f32').write_bytes(blocks)
        if args.router_detail:
            (choices, detail), = engine.apply_model(collect_routes)
            if len(choices) != positions*28*10*4 or len(detail) != positions*28*1034*4:
                raise ValueError('unexpected router extent')
            meta['router'] = dict(blocks=routed, ids='observed logical', weights='replayed',
                                  routes_sha256=hashlib.sha256(choices).hexdigest(),
                                  detail_sha256=hashlib.sha256(detail).hexdigest())
            (args.output/'routes.i32').write_bytes(choices)
            (args.output/'router.f32').write_bytes(detail)
    (args.output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
