# SPDX-License-Identifier: Apache-2.0
"""Adjudicate one wide GDP state entry with decimal arithmetic and fixed inputs."""
import argparse
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from nano_gdp_precision import PATTERN, positions, reader, ordered, bf
from nano_real import TURN_TOKENS


def dec(value):
    return value if isinstance(value, Decimal) else Decimal.from_float(float(value))


def nearest_bf16(value):
    """Round a finite Decimal readout once, including ties and subnormals."""
    n, d = value.copy_abs().as_integer_ratio()
    if not n:
        return float(value)
    exponent = n.bit_length() - d.bit_length()
    if n << max(-exponent, 0) < d << max(exponent, 0):
        exponent -= 1
    # Seven fractional bits. The smallest subnormal has weight 2**-133.
    shift = max(exponent, -126) - 7
    unit = d << max(shift, 0)
    q, remainder = divmod(n << max(-shift, 0), unit)
    if remainder*2 > unit or (remainder*2 == unit and q & 1):
        q += 1
    if shift > 120 or (shift == 120 and q == 256):
        raise ValueError('readout outside BF16')
    return (-q if value.is_signed() else q)*2.0**shift


def nearest(value):
    # Compare distances directly. Converting through binary64 alone can
    # incorrectly round an entry just to one side of an FP32 midpoint.
    center = np.float32(float(value))
    if not np.isfinite(center):
        raise ValueError('state outside FP32')
    neighbors = [np.nextafter(center, np.float32(side)) for side in (-np.inf, np.inf)]
    candidates = [center] + [n for n in neighbors if np.isfinite(n)]
    return min(candidates, key=lambda x: (abs(value-dec(x)), int(x.view('u4')) & 1))


def evolve(bank, keys, values, beta, rate, bias, scale):
    decay = (-(dec(scale).exp() * (1 + (dec(rate)+dec(bias)).exp()).ln())).exp()
    row = [dec(x)*decay for x in bank]
    for features, target, logit in zip(keys, values, beta, strict=True):
        norm = (sum(dec(x)**2 for x in features) + Decimal('0.000001')).sqrt()
        key = [dec(x)/norm for x in features]
        weight = 1/(1+(-dec(logit)).exp())
        prediction = sum(x*y for x, y in zip(row, key, strict=True))
        error = weight*(dec(target)-prediction)
        row = [x+error*y for x, y in zip(row, key, strict=True)]
    return row


def decimal_readout(steps, head, channel, precision):
    """Fixed convolution and projected beta/decay, no feedback from recorded states."""
    with localcontext() as ctx:
        ctx.prec = precision
        bank = [Decimal(0)]*128
        for conv, beta, rate, bias, scale in steps:
            keys = conv[3072:12288].reshape(24, 3, 128)[head]
            values = conv[12288:].reshape(24, 3, 64)[head, :, channel]
            bank = evolve(bank, keys, values, beta.reshape(24, 3)[head],
                          rate[head], bias[head], scale[head])
        query = [dec(x) for x in conv[:3072].reshape(24, 128)[head]]
        divisor = ((sum(x*x for x in query)+Decimal('0.000001'))*128).sqrt()
        return sum(x*y for x, y in zip(bank, query, strict=True))/divisor


def inspect(read, trace, pos, layer, entry, carry=False, *, turns=False):
    steps = list(positions(trace, turns=turns))
    block = steps[pos][layer]
    head, row, col = np.unravel_index(entry, (24, 64, 128))
    def weight(name):
        return read(f'layers.{layer}.attention.'+name)

    inputs = []
    first = 0 if carry else pos
    bank = (steps[first-1][layer]['state'].reshape(24, 64, 128)[head, row]
            if first else np.zeros(128))
    for step in steps[first:pos+1]:
        current = step[layer]
        conv = current['conv']
        keys = conv[3072:12288].reshape(24, 3, 128)[head]
        values = conv[12288:].reshape(24, 3, 64)[head, :, row]

        def project(name):
            return bf(ordered(weight(name+'.weight'), current['input'].astype(np.float64)))

        inputs.append((keys, values, project('w_beta').reshape(24, 3)[head],
                       project('w_decay')[head], weight('decay.dt_bias')[head],
                       weight('decay.A_log')[head]))

    def replay():
        # Keep the entire row at the active Decimal precision across tokens.
        state = bank
        for args in inputs:
            state = evolve(state, *args)
        return state

    observed = block['state'].reshape(24, 64, 128)[head, row]
    with localcontext() as ctx:
        ctx.prec = 60
        lower = list(map(nearest, replay()))
        ctx.prec = 100
        result = replay()
        expected = np.array(list(map(nearest, result)))
        if not np.array_equal(lower, expected):
            raise ValueError('decimal precision unresolved')
        direction = np.inf if result[col] >= dec(expected[col]) else -np.inf
        adjacent = np.nextafter(expected[col], np.float32(direction))
        distance = abs(result[col]-dec(expected[col]))/abs(dec(adjacent)-dec(expected[col]))
        print('entry', entry, 'distance from rounding midpoint in ulps', float(Decimal('0.5')-distance),
              'row misses', np.count_nonzero(expected != observed))
        if not np.array_equal(expected, observed):
            raise ValueError('stored row differs from decimal rounding')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('position', type=int)
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    parser.add_argument('layer', type=int)
    parser.add_argument('entry', type=int)
    parser.add_argument('--carry', action='store_true',
                        help='start from zero and retain decimal state across all positions')
    args = parser.parse_args()
    if not 0 <= args.position < (len(TURN_TOKENS) if args.turns else 5):
        parser.error('position outside the selected fixture')
    if not (0 <= args.layer < len(PATTERN) and PATTERN[args.layer] == 'M'
            and 0 <= args.entry < 24*64*128):
        parser.error('expected a GDP sublayer and valid flat state index')
    inspect(reader(args.root), args.trace, args.position, args.layer, args.entry, args.carry,
            turns=args.turns)
