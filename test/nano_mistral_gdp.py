# SPDX-License-Identifier: Apache-2.0
"""Optional Mistral FLA fallback differential with fixed convolution inputs."""
import argparse
import ast
import hashlib
import os
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from nano_compare_device import PATTERN
from nano_connected import bf, ordered, reader
from nano_profile_delta import capture
from nano_state_rounding import decimal_readout, dec, nearest_bf16
from nano_ordered import device_profile, dot, ordered_read, tree128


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


def gate_steps(native, gate, gain):
    # Factorial order: stable/direct sigmoid, serial/tree sum and
    # sqrt-then-divide/device rsqrt. Keep all other operands fixed.
    z = gate.float().cpu().numpy()
    variants = []
    for factor in (device_profile().logistic(z), torch.sigmoid(gate.float()).cpu().numpy()):
        u = (native.astype(np.float32)*(z*factor)).reshape(24, 64)
        # One rounded odd square, fused even square plus that addend.
        even = u[:, ::2].astype(np.float64)
        partial = (even*even+np.square(u[:, 1::2])).astype(np.float32)
        for stride in (16, 8, 4, 2, 1):
            partial = partial[:, :stride]+partial[:, stride:]
        for total in (dot(u, u), partial[:, 0]):
            variance = total/np.float32(64)+np.float32(1e-5)
            inverse = torch.rsqrt(torch.tensor(variance, device=gate.device)).cpu().numpy()
            for inv in (np.float32(1)/np.sqrt(variance), inverse):
                variants.append(bf((u*inv[:, None]).ravel()*gain))
    return variants


def adjudicate(steps, native, other, pos, layer):
    for i in np.flatnonzero(native != other):
        head, channel = divmod(int(i), 64)
        lo = decimal_readout(steps, head, channel, 60)
        hi = decimal_readout(steps, head, channel, 100)
        if abs(hi-lo) > dec(1e-50):
            raise ValueError('unstable decimal read')
        a, b = native[i], other[i]
        rounded = nearest_bf16(hi)
        if nearest_bf16(lo) != rounded:
            raise ValueError('decimal precisions disagree on BF16 rounding')
        verdict = 'native' if rounded == a else 'fallback' if rounded == b else 'neither'
        print('decimal', pos, layer, i, float(a), float(b), float(hi), verdict, flush=True)


def compare(read, ref, path, split=False, rsqrt=False, decimal=False, tree=False, key_tree=False):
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
        history = []
        replay = SimpleNamespace()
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
            gate = project('o_gate')

            def normalize(vector):
                normed = torch.empty_like(vector)
                rms = torch.empty(24, device='cuda', dtype=torch.float32)
                ref['layer_norm_fwd_kernel'][(1, 24)](
                    vector, normed, gain, None, gate, None, rms,
                    1536, 1536, 1536, 64, 1, 64, 1e-5, BLOCK_N=64, ROWS_PER_BLOCK=1,
                    NORM_BEFORE_GATE=False, IS_RMS_NORM=True, ACTIVATION='silu', num_warps=1)
                return normed.float().cpu().numpy()

            result = normalize(out)
            if split:
                # Replay only the query with the native current state.
                # Zero beta and zero log decay must preserve both slots.
                fixed = torch.zeros_like(state)
                fixed[1] = gpu(row['state'].reshape(24, 64, 128), torch.float32)
                saved = fixed.clone()
                query, after = ref['fused_recurrent_gated_delta_rule_fwd'](
                    *(t.contiguous() for t in args[:3]), torch.zeros_like(args[3]).contiguous(),
                    torch.zeros_like(args[4]).contiguous(), scale=128**-0.5, initial_state=fixed,
                    cu_seqlens=offsets, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True)
                if not torch.equal(saved, after):
                    raise ValueError('query intervention changed state')
                native = ordered_read(row, tree128 if tree else dot)
                if tree or key_tree:
                    def scalar_project(name):
                        return project(name).float().cpu().numpy()
                    serial, _ = device_profile().gated(row['conv'], scalar_project, weight, replay,
                                                       contraction=tree128 if tree else dot,
                                                       key_norm=tree128)
                    np.testing.assert_array_equal(serial.ravel(), row['state'],
                                                  err_msg=f'tree state {pos} {layer}')
                variants = gate_steps(native, gate, weight('o_norm.weight'))
                np.testing.assert_array_equal(variants[int(rsqrt)], row['gated'])
                same_state = query[0, -1].reshape(-1)
                if decimal:
                    history.append((row['conv'], project('_beta').float().cpu().numpy(),
                                  project('_decay').float().cpu().numpy(),
                                  weight('decay.dt_bias'), weight('decay.A_log')))
                    adjudicate(history, native, out.float().cpu().numpy(), pos, layer)
                    if layer == 14 and pos == 2:
                        w = weight('wo.weight')
                        update = bf(ordered(w, result.astype(np.float64)))
                        np.testing.assert_array_equal(bf(ordered(w, row['gated'].astype(np.float64))),
                                                      row['update'])
                        print('projection', np.flatnonzero(update != row['update']).tolist(),
                              float(update[2080]), float(row['update'][2080]), flush=True)
                stages = [row['gated'], normalize(gpu(native)), normalize(same_state), result]
                steps = [variants[i] for i in (0, 4, 6, 7)]+[stages[1]]
                print('factorial', pos, layer,
                      *[int(np.count_nonzero(v != stages[1])) for v in variants], flush=True)
                if not all(np.isfinite(v).all() for v in variants+stages):
                    raise ValueError('nonfinite GDP intervention')
                print('gate', pos, layer,
                      *[int(np.count_nonzero(a != b)) for a, b in zip(steps, steps[1:])],
                      flush=True)
                print('split', pos, layer,
                      *[int(np.count_nonzero(a != b)) for a, b in zip(stages, stages[1:])],
                      int(np.count_nonzero(same_state.float().cpu().numpy() != native)),
                      int(torch.count_nonzero(out != same_state).item()), flush=True)
                if pos == 0 and layer == 38:
                    print('factorial43', [float(v[43]) for v in variants], flush=True)
                    print('gate43', [float(v[43]) for v in steps], flush=True)
                    print('split43', [float(v[43]) for v in stages], flush=True)
            error = abs(state[1].cpu().numpy().ravel().astype(np.float64)-row['state'])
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
    parser.add_argument('--split-ordered', action='store_true',
                        help='isolate gate, query and state on ordinary FP32 traces')
    parser.add_argument('--split-rsqrt', action='store_true',
                        help='require device rsqrt in the native gated read reconstruction')
    reduction = parser.add_mutually_exclusive_group()
    reduction.add_argument('--tree', action='store_true', help='require exact tree state replay')
    reduction.add_argument('--key-tree', action='store_true', help='tree only for key normalization')
    parser.add_argument('--decimal', action='store_true', help='replay disputed reads from zero')
    args = parser.parse_args()
    if (args.tree or args.key_tree) and not args.split_rsqrt:
        parser.error('tree replay requires --split-rsqrt')
    if args.decimal and not (args.split_ordered or args.split_rsqrt):
        parser.error('decimal replay requires a split control')
    if args.split_ordered and args.split_rsqrt:
        parser.error('choose one native gate policy')
    gpu_id = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu_id.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_id:
        parser.error('launch through tools/run_cuda_smoke.py')
    with torch.inference_mode():
        ref = reference(args.source)
        read = reader(args.checkpoint)
        failed = [x for path in args.traces for x in compare(
            read, ref, path, args.split_ordered or args.split_rsqrt, args.split_rsqrt, args.decimal,
            args.tree, args.key_tree)]
        if len(failed) != 160*len(args.traces) or any(failed):
            raise SystemExit('Mistral fallback GDP differential failed')
