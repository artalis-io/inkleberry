# SPDX-License-Identifier: Apache-2.0
"""Isolate the first differing routed block using identical five-row inputs."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from nano_compare_device import PATTERN
from nano_mistral_boundaries import bind_attention, bind_gdp, bind_ops
from nano_nemo_blocks import methods
from nano_nemo_text import block, checkpoint
from nano_profile_delta import capture


def inspect(ref, read, native, blocks, layer, fixed_inputs=False):
    mixers = [i for i, kind in enumerate(PATTERN) if kind in 'M*']
    index = mixers.index(layer)
    if not index or PATTERN[layer+1] != 'E':
        raise ValueError('expected a routed block with a predecessor')
    prefix = 5
    for i, previous in enumerate(mixers[:index]):
        for pos in range(5):
            if not np.array_equal(blocks[pos, i], native[pos, previous]['streams']):
                prefix = min(prefix, pos)
    if prefix == 0 or (not fixed_inputs and prefix < 5):
        raise ValueError('earlier stream discrepancy outside intervention')
    print('identical prefix length', prefix)
    incoming = torch.from_numpy(blocks[:, index-1]).to('cuda', torch.bfloat16)[None].contiguous()
    observed = {}

    def tap(fn, before, after):
        def apply(x, *args, **kwargs):
            if before:
                observed[before] = x
            result = fn(x, *args, **kwargs)
            observed[after] = result
            return result
        return apply

    original = ref.Nemotron4ShortcutMoEBlock_forward

    def observe(obj, *args, **kwargs):
        moe = obj.moe.args[0]
        moe.fc1_latent_proj = tap(moe.fc1_latent_proj, 'shortcut', 'latent')
        moe.fc2_norm = tap(moe.fc2_norm, 'sum', 'norm')
        moe.fc2_latent_proj = tap(moe.fc2_latent_proj, None, 'up')
        obj.moe.shared_experts = tap(obj.moe.shared_experts, 'feed', 'shared')
        name = 'self_attn' if obj.is_attention else 'mixer'
        setattr(obj, name, tap(getattr(obj, name), 'input', 'update'))
        return original(obj, *args, **kwargs)

    ref.Nemotron4ShortcutMoEBlock_forward = observe
    ref.dense_activation = tap(ref.dense_activation, None, 'activation')
    routes = []
    output = block(ref, read, layer, incoming, True, routes, True)
    np.testing.assert_array_equal(output[0].float().cpu().numpy(), blocks[:, index])
    if fixed_inputs:
        # Keep all five rows to preserve expert batch shapes. Replace only
        # the incoming residuals and prove the common prefix is unaffected.
        before = output.clone()
        predecessor = mixers[index-1]
        rows = np.stack([native[p, predecessor]['streams'] for p in range(5)])
        incoming = torch.from_numpy(rows).to('cuda', torch.bfloat16)[None].contiguous()
        routes.clear()
        observed.clear()
        output = block(ref, read, layer, incoming, True, routes, True)
        if not torch.equal(before[:, :prefix], output[:, :prefix]):
            raise ValueError('suffix intervention changed common prefix')
    (ids, detail), = routes
    observed.update(ids=ids, gate=detail[:, :512], weights=detail[:, -10:], streams=output)
    missed = []
    fixed = {}
    for field, tensor in observed.items():
        expected = np.stack([native[p, layer][field] for p in range(5)])
        actual = tensor.reshape(5, -1).float().cpu().numpy()
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(field)
        error = abs(actual.astype(np.float64)-expected)
        changed = np.argwhere(error)
        if len(changed):
            missed.append(field)
            p, i = changed[0]
            print(field, len(changed), 'max', error.max(), 'first', p, i,
                  float(actual[p, i]), float(expected[p, i]))
        else:
            print(field, 'exact', actual.size)
        if field in ('update', 'shared', 'up'):
            fixed[field] = torch.from_numpy(expected).to('cuda')[None]

    def write(x, y, branch):
        prefix = f'layers.{layer}.{branch}_connection.writer.'
        return ref.regions.write(x, y, read(prefix+'write_logit'),
                                 read(prefix+'discount.retention_logit'))

    for mask in range(8):
        def choose(field, flag):
            if mask & flag:
                return fixed[field]
            return observed[field].reshape(1, 5, -1).float()

        middle = write(incoming, choose('update', 1), 'attention')
        result = write(middle, choose('shared', 2)+choose('up', 4), 'ffn')
        if not mask and not torch.equal(result, output):
            raise ValueError('write replay changed observed output')
        print('native update mask', mask, 'stream changes',
              (result.float() != torch.from_numpy(np.stack(
                  [native[p, layer]['streams'] for p in range(5)])).to('cuda')).count_nonzero().item())
    if missed:
        raise ValueError('shortcut discrepancies: '+', '.join(missed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'shortcut', 'mistral', 'blocks', 'trace'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--layer', type=int, default=14)
    parser.add_argument('--fixed-inputs', action='store_true',
                        help='replay all five native inputs after checking the original block')
    args = parser.parse_args()
    uuid = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        parser.error('launch through tools/run_cuda_smoke.py')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with torch.inference_mode():
        ref = methods(args.shortcut, True, True)
        ref.serial_mixers = ref.serial_route = ref.router_detail = True
        bind_ops(ref, args.mistral, True, True)
        bind_gdp(ref, args.mistral)
        bind_attention(ref, args.mistral)
        blocks = np.fromfile(args.blocks, '<f4').reshape(5, 40, 9216)
        inspect(ref, checkpoint(args.root, 'cuda'), capture(args.trace)[0], blocks, args.layer, args.fixed_inputs)
