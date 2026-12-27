# SPDX-License-Identifier: Apache-2.0
"""Optional Mistral FLA fallback differential with fixed convolution inputs."""
import argparse
import ast
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from nano_compare_device import PATTERN
from nano_connected import bf, ordered, reader
from nano_profile_delta import capture


def reference(directory):
    # The pinned FLA op.py uses tl.exp when FLA_USE_FAST_OPS is unset.
    env = dict(torch=torch, triton=triton, tl=tl, exp=tl.exp, F=torch.nn.functional,
               __name__='ifn_mistral_fla')
    for file, digest, names in [
        ('gdp.py', '9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9',
         {'_expand_householder_updates', 'compute_log_decay'}),
        ('fused_recurrent.py', '0e9da0158383f5c15526e42e752e9b1f2d1c7e3a0d06cfd73bfa070936d1a9e2',
         {'fused_recurrent_gated_delta_rule_fwd_kernel', 'fused_recurrent_gated_delta_rule_fwd'}),
        ('layernorm_guard.py', 'b543cfbe6d281342587179e26419888ee99ef08b0be382b5d792ca42aaa152d6',
         {'layer_norm_fwd_kernel'}),
    ]:
        path = directory/file
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError('unreviewed Mistral source')
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if len(tree.body) != len(names):
            raise ValueError('incomplete recurrence definitions')
        exec(compile(tree, str(path), 'exec'), env)
    return env


def compare(read, ref, path):
    blocks, digest = capture(path)
    print('trace', digest, flush=True)
    offsets = torch.tensor([0, 3], device='cuda', dtype=torch.int32)
    slots = torch.ones((1, 3), device='cuda', dtype=torch.int32)
    for layer, letter in enumerate(PATTERN):
        if letter != 'M':
            continue

        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        def gpu(x, dtype=torch.bfloat16):
            return torch.tensor(x, device='cuda', dtype=dtype)

        state = torch.zeros((2, 24, 64, 128), device='cuda', dtype=torch.float32)
        gain = gpu(weight('o_norm.weight'))
        for pos in range(5):
            row = blocks[pos, layer]

            def project(name):
                return gpu(bf(ordered(weight('w'+name+'.weight'), row['input'].astype(np.float64))))

            q, k, v = gpu(row['conv']).split([3072, 9216, 4608])
            decay = ref['compute_log_decay'](gpu(weight('decay.A_log'), torch.float32),
                                              project('_decay'), gpu(weight('decay.dt_bias'),
                                                                     torch.float32), None)
            beta = project('_beta').float().sigmoid().reshape(1, 24, 3)
            args = ref['_expand_householder_updates'](
                q.reshape(1, 24, 128), k.reshape(1, 24, 3, 128), v.reshape(1, 24, 3, 64),
                decay.reshape(1, 24), beta)
            output, state = ref['fused_recurrent_gated_delta_rule_fwd'](
                *(t.contiguous() for t in args), scale=128**-0.5, initial_state=state,
                cu_seqlens=offsets, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True)
            out = output[0, -1].reshape(-1)
            normed = torch.empty_like(out)
            rms = torch.empty(24, device='cuda', dtype=torch.float32)
            ref['layer_norm_fwd_kernel'][(1, 24)](
                out, normed, gain, None, project('o_gate'), None, rms,
                1536, 1536, 1536, 64, 1, 64, 1e-5, BLOCK_N=64, ROWS_PER_BLOCK=1,
                NORM_BEFORE_GATE=False, IS_RMS_NORM=True, ACTIVATION='silu', num_warps=1)
            error = abs(state[1].cpu().numpy().ravel().astype(np.float64)-row['state'])
            result = normed.float().cpu().numpy()
            gated = abs(result-row['gated'])
            if not np.isfinite(error).all() or not np.isfinite(gated).all():
                raise ValueError('nonfinite GDP')
            if layer == 38 and pos == 0:
                print('channel43', float(result[43]), float(row['gated'][43]), flush=True)
            print(pos, layer, float(error.max()), float(error.mean()), int(np.sum(error > 2e-6)),
                  int(np.count_nonzero(gated)), float(gated.max()), flush=True)
            yield bool((error > 2e-6).any() or gated.any())
        if state[0].count_nonzero().item():
            raise ValueError('unused slot changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('traces', nargs='+', type=Path)
    args = parser.parse_args()
    gpu_id = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu_id.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_id:
        parser.error('launch through tools/run_cuda_smoke.py')
    with torch.inference_mode():
        ref = reference(args.source)
        read = reader(args.checkpoint)
        failed = [x for path in args.traces for x in compare(read, ref, path)]
        if len(failed) != 160*len(args.traces) or any(failed):
            raise SystemExit('Mistral fallback GDP differential failed')
