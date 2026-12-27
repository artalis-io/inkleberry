# SPDX-License-Identifier: Apache-2.0
"""Isolate GDP reductions on fixed projections with independent state histories."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nano_gdp_precision import PATTERN, positions, reader, ordered, bf
from nano_ordered import device_profile, dot, ordered_read, tree128
from nano_state_rounding import decimal_readout, nearest_bf16


def variants(row, project, weight, banks):
    """Bits 0..3 select tree sums for key, innovation, query norm and read."""
    values = [None]*16
    for mode, bank in enumerate(banks):
        state, _ = device_profile().gated(row['conv'], project, weight, bank,
                                         contraction=tree128 if mode & 2 else dot,
                                         key_norm=tree128 if mode & 1 else dot)
        if not mode:
            np.testing.assert_array_equal(state.ravel(), row['state'])
        for q in range(4):
            value = ordered_read(dict(conv=row['conv'], state=state), tree128 if q & 2 else dot,
                                 query_norm=tree128 if q & 1 else dot)
            values[mode+4*q] = value
    return np.stack(values)


def key_cross(controls, weight, channel):
    """Cross only key sums that change the reciprocal length for this head."""
    head = channel//64
    changes = []
    for pos, (row, _) in enumerate(controls):
        keys = row['conv'][3072:12288].reshape(24, 3, 128)[head]
        for j, k in enumerate(keys):
            def inverse(op):
                return np.float32(1)/np.sqrt(op(k, k)+np.float32(1e-6))
            if inverse(dot) != inverse(tree128):
                changes.append((pos, j))
    if len(changes) > 8:
        raise ValueError('more than 256 key combinations')
    reads = []
    for mask in range(1 << len(changes)):
        bank = SimpleNamespace()
        for pos, (row, projections) in enumerate(controls):
            def select(a, b):
                sums = dot(a, b)
                for i, (p, j) in enumerate(changes):
                    if pos == p and mask & (1 << i):
                        sums[head, j] = tree128(a[head, j], b[head, j])
                return sums

            state, _ = device_profile().gated(row['conv'], projections.__getitem__, weight, bank,
                                             key_norm=select)
            if not mask:
                np.testing.assert_array_equal(state.ravel(), row['state'])
        reads.append(ordered_read(dict(conv=row['conv'], state=state))[channel])
    print('key endpoints', reads[0], reads[-1], 'combinations', len(reads))
    for i, (pos, j) in enumerate(changes):
        bit = 1 << i
        affected = sum(reads[m] != reads[m | bit] for m in range(len(reads)) if not m & bit)
        print('key', pos, j, 'affected', affected, 'alone', reads[bit], 'except', reads[-1-bit])
    if len(set(reads)) != 1:
        raise SystemExit('GDP key intervention changed the read')


def inspect(read, trace, target=None):
    steps = list(positions(trace))
    errors = np.zeros(16, dtype=int)
    disputed = 0
    for layer, kind in enumerate(PATTERN):
        if kind != 'M' or (target and layer != target[1]):
            continue
        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        banks = [SimpleNamespace() for _ in range(4)]
        history = []
        controls = []
        for pos, blocks in enumerate(steps):
            row = blocks[layer]
            x = row['input'].astype(np.float64)
            projections = {name: bf(ordered(weight('w'+name+'.weight'), x)).astype(np.float32)
                           for name in ('_beta', '_decay', 'o_gate')}
            if target:
                controls.append((row, projections))
                if pos == target[0]:
                    return key_cross(controls, weight, target[2])
                continue
            history.append((row['conv'], projections['_beta'], projections['_decay'],
                            weight('decay.dt_bias'), weight('decay.A_log')))
            values = variants(row, projections.__getitem__, weight, banks)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite GDP read')
            for i in np.flatnonzero(np.any(values != values[0], axis=0)):
                head, channel = divmod(int(i), 64)
                a, b = [nearest_bf16(decimal_readout(history, head, channel, precision))
                        for precision in (60, 100)]
                if a != b:
                    raise ValueError('unresolved decimal read')
                disputed += 1
                errors += values[:, i] != a
                print('read', pos, layer, i, a, *values[:, i], flush=True)
    print('disputed', disputed, 'misses by mask', errors.tolist())
    if disputed:
        raise SystemExit('GDP reduction differential failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--keys', type=int, nargs=3, metavar=('POSITION', 'LAYER', 'CHANNEL'))
    args = parser.parse_args()
    if args.keys:
        pos, layer, channel = args.keys
        if not (0 <= pos < 5 and 0 <= layer < len(PATTERN) and PATTERN[layer] == 'M'
                and 0 <= channel < 1536):
            parser.error('expected a five-token GDP read coordinate')
    inspect(reader(args.checkpoint), args.trace, args.keys)
