# SPDX-License-Identifier: Apache-2.0
"""Adjudicate a one-value gate change with fixed BF16 inputs and decimal RMS."""
import argparse
import os
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from nano_gate_intervention import first_gate
from nano_connected import bf, ordered, reader
from nano_ordered import device_profile, dot, ordered_read
from nano_profile_delta import capture
from nano_state_rounding import dec, nearest


def gate_value(x, z, gain, i):
    u = [dec(a)*dec(b)/(1+(-dec(b)).exp()) for a, b in zip(x, z, strict=True)]
    # Keep the sum of squares from rounding at each addition. Otherwise
    # even four identical terms can perturb the final decimal digit.
    with localcontext() as accumulator:
        accumulator.prec = 2*accumulator.prec + 8
        mean = sum(a*a for a in u)/len(u)
    return u[i]*dec(gain)/(mean+Decimal('0.00001')).sqrt()


def bracket(a, b):
    # BF16 values have zero low words as FP32. Count signed steps from
    # zero so the check also works at subnormal and binade boundaries.
    def code(x):
        bits = int(np.float32(x).view('u4'))
        if not np.isfinite(x) or bits & 65535 or float(np.float32(x)) != float(x):
            raise ValueError('not finite BF16')
        magnitude = (bits >> 16) & 32767
        return -magnitude if bits >> 31 else magnitude

    if abs(code(a)-code(b)) != 1:
        raise ValueError('expected adjacent BF16 values')
    return sorted([dec(a), dec(b)])


def inspect(read, base, donor, device=False):
    key, index, before, after = first_gate(base, donor)
    row = base[key]
    start, i = divmod(index, 64)
    group = slice(start*64, start*64+64)
    prefix = f'layers.{key[1]}.attention.'
    x = ordered_read(row)[group]
    z = bf(ordered(read(prefix+'wo_gate.weight')[group], row['input'].astype(np.float64)))
    gain = read(prefix+'o_norm.weight').ravel()[index]
    low, high = bracket(before[index], after)
    with localcontext() as ctx:
        ctx.prec = 80
        value = gate_value(x, z, gain, i)
        ctx.prec = 140
        refined = gate_value(x, z, gain, i)
        if abs(value-refined) >= Decimal('1e-70'):
            raise ValueError('precision did not stabilize')
        midpoint = (low+high)/2
        if not low < refined < high or refined == midpoint:
            raise ValueError('not a bracketed non-tie')
        print('coordinate', key, index, 'midpoint', midpoint)
        print('decimal', str(refined)[:36], 'offset in candidate spacings',
              float((refined-midpoint)/(high-low)))
        # Retain ordered FP32 inputs to the inverse to separate upstream
        # rounding from inverse error and final multiply rounding.
        f = np.float32
        u = x.astype(f)*(z.astype(f)*device_profile().logistic(z))
        variance = f(dot(u[None], u[None])[0]/f(64)+f(1e-5))
        inv = 1/dec(variance).sqrt()
        factors = [('divide', f(1)/np.sqrt(variance)), ('nearest', nearest(inv))]
        if device:
            import torch
            t = torch.tensor([variance], dtype=torch.float32, device='cuda')
            factors.append(('rsqrt', torch.rsqrt(t).cpu().numpy()[0]))
        for name, factor in factors:
            raw = f(f(u[i]*factor)*f(gain))
            print(name, 'inverse bits', hex(int(factor.view('u4'))),
                  'raw', float(raw), 'offset', dec(raw)-midpoint, 'BF16', float(bf(raw)))
            if name == 'divide' and bf(raw) != before[index]:
                raise ValueError('ordered gate did not reproduce')
            if name == 'rsqrt' and bf(raw) != after:
                raise ValueError('device inverse did not reproduce donor')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'donor'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', action='store_true', help='check guarded Torch CUDA rsqrt')
    args = parser.parse_args()
    if args.device:
        uuid = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
        if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
            parser.error('launch through tools/run_cuda_smoke.py')
    inspect(reader(args.root), capture(args.ordered)[0], capture(args.donor)[0], args.device)
