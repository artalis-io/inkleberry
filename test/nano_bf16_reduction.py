# SPDX-License-Identifier: Apache-2.0
"""Adjudicate the first GDP projection change with identical BF16 operands."""
import argparse
from decimal import Inexact, localcontext
from pathlib import Path

import numpy as np

from nano_connected import reader
from nano_gate_rounding import bracket
from nano_profile_delta import capture
from nano_state_rounding import dec, nearest_bf16


def evaluate(w, x):
    if w.shape != x.shape or w.ndim != 1 or not w.size or w.size % 8:
        raise ValueError('expected complete octets')
    for operand in (w, x):
        if not np.isfinite(operand).all() or not np.array_equal(
                operand, operand.astype(np.float32)) or (operand.astype('f').view('I') & 65535).any():
            raise ValueError('expected BF16 operands')
    # A product of two BF16 values fits exactly in binary64. Require
    # exact FP32 products too, so no difference can be attributed to FMA.
    terms = w.astype(np.float64) * x.astype(np.float64)
    values = terms.astype(np.float32)
    if not np.array_equal(terms, values):
        raise ValueError('FMA and separate products may differ')
    sequential = np.cumsum(values, dtype=np.float32)[-1]
    lanes = np.zeros(32, np.float32)
    for i, value in enumerate(values):
        lanes[(i // 8) % 32] += value
    while lanes.size > 1:
        lower, upper = np.split(lanes, 2)
        lanes = lower + upper
    if not np.isfinite([sequential, lanes[0]]).all():
        raise ValueError('nonfinite projection')
    # Decimal inputs are exact dyadics. Trap any rounding in the sum.
    with localcontext() as ctx:
        ctx.prec = 400
        ctx.traps[Inexact] = True
        exact = sum(map(dec, terms))
    return dec(sequential), dec(lanes[0]), exact


def isolate(read, a, b):
    for (pos, layer), left in a.items():
        right = b[pos, layer]
        for field in left:
            diff = np.flatnonzero(left[field] != right[field])
            if not len(diff):
                continue
            idx = int(diff[0])
            if field == 'update' and 'gated' in left:
                matrix, row, source = 'wo', idx, 'gated'
            elif field == 'projected':
                matrix, row = ('wq', idx) if idx < 3072 else (
                    ('wk', idx - 3072) if idx < 12288 else ('wv', idx - 12288))
                source = 'input'
            else:
                raise ValueError(f'first change outside observed GDP projections: {pos}.{layer}.{field}')
            np.testing.assert_array_equal(left[source], right[source])
            w = read(f'layers.{layer}.attention.{matrix}.weight', row)
            serial, tree, exact = evaluate(w, left[source])
            observed = [left[field][idx], right[field][idx]]
            np.testing.assert_array_equal([nearest_bf16(serial), nearest_bf16(tree)], observed)
            low, high = bracket(*observed)
            with localcontext() as ctx:
                ctx.prec = 400
                midpoint = (low + high) / 2
                print(pos, layer, field, idx, matrix, row, 'serial', serial, 'tree', tree,
                      'exact', exact, 'midpoint', midpoint, 'once', nearest_bf16(exact))
            return
    raise ValueError('expected a projection mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('ordered', type=Path)
    parser.add_argument('octet', type=Path)
    parser.add_argument('--turns', action='store_true')
    args = parser.parse_args()
    traces = [capture(path, positions=26 if args.turns else 5)[0]
              for path in (args.ordered, args.octet)]
    isolate(reader(args.root), *traces)
