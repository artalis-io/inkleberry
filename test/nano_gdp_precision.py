# SPDX-License-Identifier: Apache-2.0
"""Attribute GDP misses in a private five-token trace. No acceptance gate changes."""
import argparse
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN, fields
from nano_connected import History, ordered, reader, recurrence
from nano_ordered import device_profile
from nano_real import TURN_TOKENS, bf, sigmoid


def positions(trace, *, turns=False):
    data = np.memmap(trace, dtype='=f4', mode='r')
    offset = 0
    for pos in range(len(TURN_TOKENS) if turns else 5):
        rows = {}
        for layer, name, size in fields(PATTERN, pos):
            if name in ('input', 'projected', 'conv', 'state', 'gated') and PATTERN[layer] == 'M':
                rows.setdefault(layer, {})[name] = data[offset:offset+size]
            offset += size
        yield rows
    if offset != data.size:
        raise ValueError('unexpected GDP trace extent')


def inspect(read, trace, layers):
    profile = device_profile()
    histories = {i: History() for i in layers}
    for pos, blocks in enumerate(positions(trace)):
        for layer in layers:
            row = blocks[layer]
            history = histories[layer]

            def get(name):
                return read(f'layers.{layer}.'+name)

            def capture(name, expected, limit=0):
                if name == 'projection':
                    name = 'projected'
                actual = row[name].reshape(expected.shape).astype(np.float64)
                if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise ValueError(name)
                misses = np.flatnonzero(abs(actual-expected) > limit)
                if len(misses):
                    print(pos, layer, mode, name, 'misses', len(misses), 'first', misses[0],
                          'max_abs', float(abs(actual-expected).max()), flush=True)
                return actual

            # Hold convolution, projections and prior layer inputs fixed.
            # Replay once with full affine history and once with stored FP32.
            restored = History()
            restored.extend(history)
            if pos:
                restored.state = previous[layer]['state'].reshape(24, 64, 128).astype(np.float64)
            for mode, bank in [('affine', history), ('restored', restored)]:
                recurrence(get, capture, row['input'].astype(np.float64), bank, None)
            mode = 'rounded'
            capture('state', restored.state.astype(np.float32))
            taps = np.vstack([get('attention.'+i+'_conv1d.weight') for i in 'qkv'])
            x = np.stack(history, axis=1)
            z = ordered(x, taps[:, -len(history):])
            capture('conv', bf(z*profile.logistic(z)))
            mode = 'sum32-silu64'
            capture('conv', bf(z*sigmoid(z)))
        previous = blocks


def storage(read, trace, layers):
    """Retain wide local arithmetic and narrow only the state between tokens."""
    steps = list(positions(trace))
    changed = total = 0
    for layer in layers:
        history = History()
        def get(name):
            return read(f'layers.{layer}.'+name)

        for pos, blocks in enumerate(steps):
            row = blocks[layer]
            def check(label, expected, limit=0):
                if not np.isfinite(expected).all():
                    raise ValueError(label)
                if label in ('projection', 'conv'):
                    field = 'projected' if label == 'projection' else label
                    np.testing.assert_array_equal(expected, row[field])
                if label == 'gated':
                    nonlocal changed, total
                    total += expected.size
                    misses = np.flatnonzero(expected != row[label])
                    changed += len(misses)
                    for i in misses:
                        print('gate', pos, layer, i, float(expected[i]), float(row[label][i]),
                              flush=True)
                return expected

            recurrence(get, check, row['input'].astype(np.float64), history, None,
                       wide=True, carry=True)
            history.state = history.state.astype(np.float32).astype(np.float64)
    print('gates', total, 'changed', changed)
    if changed:
        raise SystemExit('GDP storage differential failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('layers', type=int, nargs='+')
    parser.add_argument('--storage', action='store_true',
                        help='compare FP32 storage to a binary64 carry trace on fixed inputs')
    args = parser.parse_args()
    if any(i < 0 or i >= len(PATTERN) or PATTERN[i] != 'M' for i in args.layers):
        parser.error('expected GDP sublayer numbers')
    run = storage if args.storage else inspect
    run(reader(args.root), args.trace, sorted(set(args.layers)))
