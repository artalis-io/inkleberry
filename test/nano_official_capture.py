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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='new private directory')
    parser.add_argument('--blocks', action='store_true',
                        help='repeat with block taps and require identical logits')
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    args = parser.parse_args()
    tokens = TOKENS
    if args.turns:
        from nano_real import TURN_TOKENS
        tokens = TURN_TOKENS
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
    (args.output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
