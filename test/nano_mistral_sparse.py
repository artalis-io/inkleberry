# SPDX-License-Identifier: Apache-2.0
"""Fixed-selection Mistral attention differential. Use the single GPU guard."""
import argparse
import ast
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from nano_profile_delta import capture
from nano_ordered import device_profile
from nano_real import bf


def reference(path):
    digest = 'be480627a7927882ecd835fcc35dce887139dd99ddee4c7099666adc8dc5155b'
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError('unreviewed Mistral source')
    tree = ast.parse(source)
    names = {'_online_softmax_update', '_compute_bf16_tile', '_compute_fp8_tile',
             '_sparse_mqa_bf16_final_kernel', '_sparse_mqa_fp8_final_kernel'}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(tree.body) != len(names):
        raise ValueError('missing attention definitions')
    env = dict(tl=tl, triton=triton, __name__='ifn_mistral_sparse')
    exec(compile(tree, str(path), 'exec'), env)
    return env


def repack(rows):
    # Recover an exactly equivalent representation, not necessarily
    # the unique initial scale when the largest value rounds to 224.
    x = rows.reshape(-1, 4, 128)
    peak = x.abs().amax(dim=2, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(torch.where(peak == 0, 448., peak)/448.)))
    code = (x/scale).to(torch.float8_e4m3fn)
    if not torch.equal(code.float()*scale, x):
        raise ValueError('cache reconstruction mismatch')
    return torch.cat((code.view(torch.uint8).flatten(1),
                      scale.contiguous().view(torch.uint8).flatten(1)), dim=1)


def attention(ref, query, rows, selected, packed):
    q = torch.tensor(query.reshape(16, 256), device='cuda', dtype=torch.bfloat16)
    ids = torch.tensor(selected.astype(np.int32), device='cuda')
    out = torch.empty_like(q)
    peak = torch.empty(16, device='cuda', dtype=torch.float32)
    lse = torch.empty_like(peak)
    if packed:
        cache = repack(rows)
        args = (cache.view(torch.float8_e4m3fn), cache)
        name = '_sparse_mqa_fp8_final_kernel'
    else:
        cache = rows.bfloat16()
        if not torch.equal(cache.float(), rows):
            raise ValueError('cache not representable in BF16')
        args = (cache,)
        name = '_sparse_mqa_bf16_final_kernel'
    ref[name][(1, 1)](q, *args, ids, q, out, peak, lse, len(rows), 16, len(selected),
                      4096, 256, cache.stride(0), len(selected), 4096, 256, 16, 1,
                      math.log2(math.e)/16, 16, 64, 128 if packed else 256, False,
                      math.log(2.), num_warps=4, num_stages=2)
    if not all(torch.isfinite(v).all() for v in (peak, lse, out)):
        raise ValueError('nonfinite attention')
    return out.flatten().float().cpu().numpy()


def compare(ref, path, bf16_p):
    blocks, digest = capture(path)
    print('trace', digest, flush=True)
    history = {}
    totals = {}
    for (pos, layer), x in blocks.items():
        if 'selected' not in x:
            continue
        cache = history.setdefault(layer, [])
        cache.append(np.concatenate((x['k'], x['v'])))
        rows = np.stack(cache)
        ids = x['selected']
        if len(rows) != pos+1 or sorted(ids.tolist()) != list(range(pos+1)):
            raise ValueError('incorrect visible rows')
        kv = torch.tensor(rows, device='cuda')
        plain, packed = (attention(ref, x['query'], kv, ids, flag) for flag in (False, True))
        keys, values = np.split(rows[ids].astype(np.float64), 2, axis=1)
        ordered, rounded_native = [
            bf(device_profile().attend(x['query'].reshape(16, 256), keys, values,
                                       bf16_p=mode).ravel()) for mode in (False, True)]
        np.testing.assert_array_equal(rounded_native if bf16_p else ordered, x['attended'],
                                      err_msg=f'native attention replay {pos} {layer}')
        scores = x['query'].reshape(16, 256).astype(np.float64) @ keys.T/16
        p = np.exp(scores-scores.max(axis=1, keepdims=True))
        exact = bf(((p @ values)/p.sum(axis=1, keepdims=True)).ravel())
        rounded = bf(((bf(p) @ values)/p.sum(axis=1, keepdims=True)).ravel())
        for label, a, b in [('cache', packed, plain), ('native', packed, x['attended']),
                            ('ordered vs FP8', ordered, packed),
                            ('rounded native vs FP8', rounded_native, packed),
                            ('rounded native vs BF16', rounded_native, plain),
                            ('native vs FP64', x['attended'], exact),
                            ('official vs FP64', packed, exact), ('rounded P', packed, rounded)]:
            delta = abs(a.astype(np.float64)-b)
            count, misses, peak, total = totals.get(label, (0, 0, 0., 0.))
            if delta.any() and not misses:
                print('first', label, pos, layer, int(np.flatnonzero(delta)[0]), flush=True)
            totals[label] = (count+delta.size, misses+int(np.count_nonzero(delta)),
                             max(peak, float(delta.max())), total+float(delta.sum()))
    if len(history) != 8 or any(len(v) != 5 for v in history.values()):
        raise ValueError('incomplete sparse coverage')
    for label, (count, misses, peak, total) in totals.items():
        print(label, count, misses, peak, total/count, flush=True)
    return any(row[1] for row in totals.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('traces', nargs='+', type=Path)
    parser.add_argument('--bf16-p', action='store_true',
                        help='require exact numerator-rounded replay for this control')
    args = parser.parse_args()
    gpu = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not gpu.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
        parser.error('use the repository single-GPU idle guard')
    with torch.inference_mode():
        kernels = reference(args.source)
        failed = [compare(kernels, trace, args.bf16_p) for trace in args.traces]
        if any(failed):
            raise SystemExit('Mistral sparse differential failed')
