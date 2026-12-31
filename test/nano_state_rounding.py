# SPDX-License-Identifier: Apache-2.0
"""Adjudicate wide GDP state observations with decimal arithmetic and fixed inputs."""
import argparse
import math
import os
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from nano_connected import History, recurrence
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


def compare_row(read, steps, pos, layer, entry, carry):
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
        return expected, observed


def inspect(read, trace, pos, layer, entry, carry=False, *, turns=False):
    steps = list(positions(trace, turns=turns))
    expected, observed = compare_row(read, steps, pos, layer, entry, carry)
    if not np.array_equal(expected, observed):
        raise ValueError('stored row differs from decimal rounding')


def serial_update(bank, conv, beta, rate, bias, scale, *, decay_override=None, beta_override=None):
    """Fixed-input innovation form with binary64 accumulation in key order."""
    keys = conv[3072:12288].astype(np.float64).reshape(24, 3, 128)
    values = conv[12288:].astype(np.float64).reshape(24, 3, 64)
    decay = []
    for d, a in zip(rate+bias, scale, strict=True):
        softplus = max(d, 0.)+math.log1p(math.exp(-abs(d)))
        decay.append(math.exp(-math.exp(a)*softplus))
    factors = np.array(decay) if decay_override is None else decay_override
    state = bank*factors[:, None, None]
    for j in range(3):
        k = keys[:, j]
        length = np.cumsum(k*k, axis=1)[:, -1]
        k = k*(1/np.sqrt(length+1e-6))[:, None]
        dot = np.cumsum(state*k[:, None, :], axis=2)[:, :, -1]
        logit = beta[:, j]
        e = np.array([math.exp(-abs(b)) for b in logit])
        weight = np.where(logit < 0, e, 1.)/(1+e)
        if beta_override is not None:
            weight = beta_override[:, j]
        correction = weight[:, None]*(values[:, j]-dot)
        state += k[:, None, :]*correction[:, :, None]
    return state


def carry_inputs(read, steps):
    for layer, kind in enumerate(PATTERN):
        if kind != 'M':
            continue

        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        bias, scale = weight('decay.dt_bias'), weight('decay.A_log')
        beta, rate = weight('w_beta.weight'), weight('w_decay.weight')
        for pos, blocks in enumerate(steps):
            block = blocks[layer]
            x = block['input'].astype(np.float64)
            yield (layer, pos, block, bf(ordered(beta, x)).reshape(24, 3),
                   bf(ordered(rate, x)), bias, scale)


def device_factors(rows, runtime, probe):
    # The helper sees only the projected factors, never the state or output.
    data = np.stack([np.column_stack((rate, bias, scale, beta))
                     for _, _, _, beta, rate, bias, scale in rows]).astype('=f4')
    if data.shape != (32*26, 24, 6) or not np.isfinite(data).all():
        raise ValueError('invalid carry factor inputs')
    guard = Path(__file__).resolve().parents[1]/'tools'/'run_cuda_smoke.py'
    raw = subprocess.check_output([sys.executable, '-B', str(guard), runtime, probe],
                                  input=data.tobytes(),
                                  env=dict(os.environ, INKLEBERRY_TEST_GUARD_STDERR='1'))
    factors = np.frombuffer(raw, '=f8').reshape(32*26, 24, 4)
    if not np.isfinite(factors).all() or np.any((factors < 0) | (factors > 1)):
        raise ValueError('invalid device factors')
    return factors


def serial_carry(read, steps, device=None):
    rows = list(carry_inputs(read, steps))
    factors = device_factors(rows, *device) if device else None
    failures = 0
    for mode in range(4 if device else 1):
        total = misses = 0
        for i, (layer, pos, block, beta, rate, bias, scale) in enumerate(rows):
            if pos == 0:
                bank = np.zeros((24, 64, 128))
            bank = serial_update(bank, block['conv'], beta, rate, bias, scale,
                                 decay_override=factors[i, :, 0] if mode & 1 else None,
                                 beta_override=factors[i, :, 1:] if mode & 2 else None)
            expected = bank.astype(np.float32).ravel()
            actual = block['state']
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise ValueError('nonfinite GDP state')
            changed = np.flatnonzero(expected != actual)
            total += len(expected)
            misses += len(changed)
            if len(changed):
                print('mode', mode, 'position', pos, 'layer', layer, 'count', len(changed),
                      'first', changed[0], flush=True)
        print('mode', mode, 'serial carry entries', total, 'misses', misses)
        failures += misses
    if failures:
        raise ValueError('serial state comparison failed')


def scan_carry(read, steps):
    # Recompute every affine update. The connected summary retains only the
    # first index per tensor, so reading its misses cannot cover a whole row.
    disputed = device_errors = affine_errors = 0
    for layer, kind in enumerate(PATTERN):
        if kind != 'M':
            continue
        history = History()

        def get(name):
            return read(f'layers.{layer}.'+name)

        for pos, blocks in enumerate(steps):
            block = blocks[layer]

            def check(name, value, limit=0):
                nonlocal disputed, device_errors, affine_errors
                if name != 'state':
                    field = 'projected' if name == 'projection' else name
                    np.testing.assert_array_equal(value, block[field])
                    return value
                observed = block['state']
                if not np.isfinite(value).all() or not np.isfinite(observed).all():
                    raise ValueError('nonfinite GDP state')
                for i in np.flatnonzero(value.ravel() != observed):
                    print('position', pos, 'layer', layer, flush=True)
                    expected, actual = compare_row(read, steps, pos, layer, int(i), True)
                    disputed += 1
                    device_errors += int(expected[i % 128] != actual[i % 128])
                    affine_errors += int(expected[i % 128] != value.ravel()[i])
                return value

            recurrence(get, check, block['input'].astype(np.float64), history, None,
                       wide=True, carry=True)
    print('disputed', disputed, 'device misses', device_errors, 'affine misses', affine_errors)
    if disputed:
        raise ValueError('exact state comparison failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('position', type=int, nargs='?')
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    parser.add_argument('layer', type=int, nargs='?')
    parser.add_argument('entry', type=int, nargs='?')
    scans = parser.add_mutually_exclusive_group()
    scans.add_argument('--serial-carry', action='store_true',
                       help='check every state via serial binary64 innovation updates')
    scans.add_argument('--scan-carry', action='store_true',
                       help='check every disputed carry entry from reset')
    parser.add_argument('--carry', action='store_true',
                        help='start from zero and retain decimal state across all positions')
    parser.add_argument('--device-factors', nargs=2, metavar=('CUDA_RUNTIME_PATH', 'PROBE'),
                        help='cross CUDA decay and beta under the idle guard')
    args = parser.parse_args()
    if args.device_factors and not (args.serial_carry and args.turns):
        parser.error('device factors require --serial-carry --turns')
    if args.scan_carry or args.serial_carry:
        if args.carry or args.position is not None:
            parser.error('carry scan takes no other state mode or coordinate')
        steps = list(positions(args.trace, turns=args.turns))
        read = reader(args.root)
        if args.serial_carry:
            serial_carry(read, steps, args.device_factors)
        else:
            scan_carry(read, steps)
        raise SystemExit(0)
    if args.entry is None:
        parser.error('supply position, layer and entry or a carry scan')
    if not 0 <= args.position < (len(TURN_TOKENS) if args.turns else 5):
        parser.error('position outside the selected fixture')
    if not (0 <= args.layer < len(PATTERN) and PATTERN[args.layer] == 'M'
            and 0 <= args.entry < 24*64*128):
        parser.error('expected a GDP sublayer and valid flat state index')
    inspect(reader(args.root), args.trace, args.position, args.layer, args.entry, args.carry,
            turns=args.turns)
