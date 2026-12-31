# SPDX-License-Identifier: Apache-2.0
"""Replay routed expert boundaries with the pinned vLLM Torch MXFP8 reference."""
import argparse
import ast
import hashlib
from pathlib import Path

import numpy as np
import torch

from nano_connected import dynamic, ordered, reader
from nano_profile_delta import capture
from nano_real import mxfp4

DIGEST = 'f7a56c7534969d7392ed74769eea4f93c0f9d0e610d91e132ce78987225d35fe'


def reference(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError('unreviewed MXFP8 source')
    tree = ast.parse(source)
    name = '_mxfp8_e4m3_quantize_torch'
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(tree.body) != 1:
        raise ValueError('missing MXFP8 definition')
    env = dict(torch=torch, MXFP8_BLOCK_SIZE=32, MXFP8_VALUE_DTYPE=torch.float8_e4m3fn)
    exec(compile(tree, str(path), 'exec'), env)
    return env[name]


def convert(ref, x, report, key, fixture=None):
    x = x.float().reshape(1, -1)
    codes, scales = ref(x)
    restored = torch.ldexp(codes.float().reshape(-1, 32),
                           scales.int().reshape(-1, 1)-127).flatten().double().numpy()
    if fixture is not None:
        # Fixed 257-byte records, little-endian inputs, restored values and scale.
        pairs = np.stack((x.numpy().reshape(-1, 32), restored.reshape(-1, 32)), axis=1)
        if not np.isfinite(pairs).all():
            raise ValueError('nonfinite fixture')
        raw_bytes = pairs.astype('<f4').view(np.uint8).reshape(-1, 256)
        fixture.write(np.column_stack((raw_bytes, scales.numpy().ravel())).tobytes())
    # Compare three distinct policies without replacing the Torch result.
    # The mathematical replay allows unbounded exponents. The device
    # dynamic codec clears groups whose biased exponent would be zero.
    raw = x.double().numpy().reshape(-1, 32)
    expected = dynamic(raw)
    device = expected.copy()
    device[abs(raw).max(axis=1) <= np.ldexp(448., -127)] = 0
    for name, candidate in [('mathematical', expected), ('device', device)]:
        diff = abs(candidate.ravel()-restored)
        summary = report[name]
        summary['count'] += diff.size
        summary['misses'] += int(np.count_nonzero(diff))
        summary['maximum'] = max(summary['maximum'], float(diff.max()))
        if diff.any() and 'first' not in summary:
            i = int(np.flatnonzero(diff)[0])
            group = i//32
            summary['first'] = dict(key=key, index=i, peak=float(abs(raw[group]).max()),
                                    scale=int(scales[0, group]), value=float(restored[i]),
                                    compared=float(candidate.ravel()[i]))
            print(name, summary['first'], flush=True)
    return restored


def probe(read, ref, trace, bf16_sum=False, fixture=None):
    blocks, digest = capture(trace)
    print(torch.__version__, digest, flush=True)
    report = {name: dict(count=0, misses=0, maximum=0.)
              for name in ('mathematical', 'device')}
    total = 0
    for (pos, layer), block in blocks.items():
        if 'ids' not in block:
            continue

        def get(name):
            return read(f'layers.{layer}.'+name)

        latent = convert(ref, torch.tensor(block['latent']), report, (pos, layer, 'w1'), fixture)
        aggregate = torch.zeros(768, dtype=torch.bfloat16)
        for i, expert in enumerate(block['ids']):
            prefix = f'experts.{expert}.'
            first = torch.from_numpy(ordered(mxfp4(get, prefix+'w1'), latent))
            # The FP32 diagnostic computes tanh in binary64 before casting.
            active = torch.relu(16*torch.tanh(first/16).float()).square()
            hidden = convert(ref, active, report, (pos, layer, 'w2', i), fixture)
            result = torch.from_numpy(ordered(mxfp4(get, prefix+'w2'), hidden))
            if bf16_sum:
                term = result.float()*float(block['weights'][i])
                aggregate.add_(term.bfloat16())
            expected = result.bfloat16().float().numpy()
            np.testing.assert_array_equal(expected, block['individual'].reshape(10, 768)[i],
                                          err_msg=f'{pos} {layer} {i}')
            total += 1
        if bf16_sum:
            np.testing.assert_array_equal(aggregate.float().numpy(), block['sum'],
                                          err_msg=f'aggregate {pos} {layer}')
        if layer == max(k for p, k in blocks if p == pos and 'ids' in blocks[p, k]):
            print('position', pos, 'cumulative experts', total, flush=True)
    print(report, flush=True)
    if any(row['misses'] for row in report.values()):
        raise ValueError('MXFP8 conversion mismatch')
    if total != 1400:
        raise ValueError('incomplete routed coverage')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'root', 'trace'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--bf16-sum', action='store_true',
                        help='verify pre-rounding weights and ordered BF16 accumulation')
    parser.add_argument('--export-groups', type=Path,
                        help='write private Torch operands for CUDA replay, retaining all checks')
    args = parser.parse_args()
    ref = reference(args.source)
    if args.export_groups:
        import os
        fd = os.open(args.export_groups, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'wb') as fixture:
            probe(reader(args.root), ref, args.trace, args.bf16_sum, fixture)
    else:
        probe(reader(args.root), ref, args.trace, args.bf16_sum)
