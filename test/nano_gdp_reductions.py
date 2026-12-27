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


def inspect(read, trace):
    steps = list(positions(trace))
    errors = np.zeros(16, dtype=int)
    disputed = 0
    for layer, kind in enumerate(PATTERN):
        if kind != 'M':
            continue
        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        banks = [SimpleNamespace() for _ in range(4)]
        history = []
        for pos, blocks in enumerate(steps):
            row = blocks[layer]
            x = row['input'].astype(np.float64)
            projections = {name: bf(ordered(weight('w'+name+'.weight'), x)).astype(np.float32)
                           for name in ('_beta', '_decay', 'o_gate')}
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
    args = parser.parse_args()
    inspect(reader(args.checkpoint), args.trace)
