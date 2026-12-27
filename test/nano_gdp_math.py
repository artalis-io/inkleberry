# SPDX-License-Identifier: Apache-2.0
"""Cross Linux libm and rounded binary64 GDP functions on paired private traces."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nano_connected import bf, ordered, reader
from nano_ordered import gated, math32, device_math
from nano_profile_delta import capture
from nano_real import TURN_TOKENS


def variants(left, right, project, weight, banks, libraries=(math32, device_math)):
    for key in ('input', 'conv'):
        np.testing.assert_array_equal(left[key], right[key])
    values = []
    for mask, bank in enumerate(banks):
        state, gate = gated(left['conv'], project, weight, bank, libraries[mask & 1],
                            beta_math=libraries[(mask >> 1) & 1], gate_math=libraries[mask >> 2])
        if mask == 0 or mask == 7:
            row = left if mask == 0 else right
            np.testing.assert_array_equal(state.ravel(), row['state'])
            np.testing.assert_array_equal(gate, row['gated'])
        values.append(gate)
    return np.stack(values)


def compare(read, cpu, device):
    positions = len(TURN_TOKENS)
    a, first = capture(cpu, positions=positions)
    b, second = capture(device, positions=positions)
    if first == second:
        raise ValueError('expected distinct traces')
    print(first, second)
    layers = sorted({key[1] for key, row in a.items()
                     if 'gated' in row and not np.array_equal(row['gated'], b[key]['gated'])})
    if not layers:
        raise ValueError('no gate disagreement')
    for layer in layers:
        banks = [SimpleNamespace() for _ in range(8)]
        def weight(name):
            return read(f'layers.{layer}.attention.'+name)
        matrices = {n: weight('w'+n+'.weight') for n in ('_beta', '_decay', 'o_gate')}
        for t in range(positions):
            left, right = a[t, layer], b[t, layer]
            x = left['input'].astype(np.float64)
            projected = {n: bf(ordered(w, x)) for n, w in matrices.items()}
            gates = variants(left, right, projected.__getitem__, weight, banks)
            for channel in np.flatnonzero(gates[0] != gates[7]):
                print(t, layer, channel, *gates[:, channel], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('device', type=Path)
    args = parser.parse_args()
    compare(reader(args.root), args.cpu, args.device)
