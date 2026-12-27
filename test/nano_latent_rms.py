# SPDX-License-Identifier: Apache-2.0
"""Compare routed RMS on identical native aggregates, independent of routing."""
import argparse
from decimal import Decimal, localcontext
import os
from pathlib import Path

import numpy as np
import torch

from nano_connected import norm, pairwise_norm, reader
from nano_nemo_text import norm as mixed_norm
from nano_profile_delta import capture
from nano_state_rounding import dec, nearest_bf16


def decimal_rms(row, gain, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        squares = sum(dec(x)**2 for x in row)
        divisor = (squares/len(row)+Decimal('0.00001')).sqrt()
        return np.array([nearest_bf16(dec(x)*dec(w)/divisor)
                         for x, w in zip(row, gain, strict=True)])


def compare(read, data, pairwise):
    counts = np.zeros(4, dtype=int)
    rows = 0
    for p, layer in data:
        if p or 'sum' not in data[p, layer]:
            continue
        gain = read(f'layers.{layer}.routed_expert_norm.weight')
        batch = np.stack([data[pos, layer]['sum'] for pos in range(5)])
        def gpu(x):
            return torch.tensor(x, device='cuda', dtype=torch.bfloat16)
        mixed = mixed_norm(gpu(gain))(gpu(batch)[None])[0].float().cpu().numpy()
        for pos, x in enumerate(batch):
            recorded = data[pos, layer]['norm']
            replay = pairwise_norm if pairwise else norm
            np.testing.assert_array_equal(replay(x, gain), recorded)
            other = mixed[pos]
            expected = decimal_rms(x, gain, 100)
            np.testing.assert_array_equal(decimal_rms(x, gain, 60), expected)
            variants = [recorded, other, pairwise_norm(x, gain)]
            counts[:3] += [np.count_nonzero(y != expected) for y in variants]
            counts[3] += np.count_nonzero(recorded != other)
            rows += 1
            for i in np.flatnonzero((recorded != other) | (expected != recorded)):
                print('read', pos, layer, i, *(float(y[i]) for y in variants), expected[i])
    print('rows', rows, 'native mixed pairwise vs decimal, native vs mixed', counts)
    if rows != 140 or counts.any():
        raise SystemExit('latent RMS differential failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--pairwise', action='store_true', help='require native pairwise RMS replay')
    args = parser.parse_args()
    uuid = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        parser.error('launch through tools/run_cuda_smoke.py')
    with torch.inference_mode():
        blocks, digest = capture(args.trace)
        print('trace', digest, flush=True)
        compare(reader(args.checkpoint), blocks, args.pairwise)
