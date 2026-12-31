# SPDX-License-Identifier: Apache-2.0
"""Replay the captured Mistral dense activation table on the ordered trace."""
import argparse
from decimal import localcontext
from pathlib import Path

import numpy as np

from nano_connected import dynamic, reader, scaled
from nano_ordered import activate
from nano_profile_delta import capture
from nano_real import TURN_TOKENS
from nano_state_rounding import dec, nearest_bf16


def ideal_square(x, precision):
    # Evaluate the real activation before one BF16 rounding. Above 256
    # the distance from the asymptote is below 1024*exp(-32) < 0.5.
    if x >= 256:
        return 256.
    with localcontext() as ctx:
        ctx.prec = precision
        e = (-dec(x)/8).exp()
        return nearest_bf16((16*(1-e)/(1+e))**2)


def curve_deltas(table):
    codes = np.arange(32640, dtype=np.uint32)
    domain = (codes << 16).view(np.float32).astype(np.float64)
    expected = activate(domain)
    for code in np.flatnonzero(expected != table):
        x = domain[code]
        ideal = ideal_square(x, 80)
        if ideal != ideal_square(x, 140):
            raise ValueError('unstable activation reference')
        print('code', code, 'scalar', expected[code], 'Mistral', float(table[code]),
              'single rounding', ideal, flush=True)


def compare(read, path, table, *, turns=False):
    blocks, digest = capture(path, positions=len(TURN_TOKENS) if turns else 5)
    print(digest, flush=True)
    total = misses = changed = feeds = converted = 0
    for (pos, layer), x in blocks.items():
        if 'activation' not in x:
            continue
        base = f'layers.{layer}.shared_experts.' if 'ids' in x else f'layers.{layer+1}.ffn.ffn.'
        hidden = scaled(read, base+'w1', x['feed'].astype(np.float64))
        expected = activate(hidden)
        np.testing.assert_array_equal(expected, x['activation'])
        indices = np.where(hidden > 0, hidden, 0.).astype(np.float32).view(np.uint32) >> 16
        actual = table[indices].astype(np.float64)
        total += len(actual)
        where = np.flatnonzero(actual != expected)
        if not len(where):
            continue
        feeds += 1
        misses += len(where)
        values = dynamic(actual)
        difference = int(np.count_nonzero(values != dynamic(expected)))
        converted += difference
        if difference:
            np.testing.assert_array_equal(scaled(read, base+'w2', expected), x['shared'])
            result = scaled(read, base+'w2', actual)
            changed += int(np.count_nonzero(result != x['shared']))
        print(pos, layer, len(where), 'codes', np.unique(indices[where]), 'after MXFP8',
              difference, 'cumulative W2 changes', changed, flush=True)
    print('values', total, 'activation differences', misses, 'feeds affected', feeds,
          'converted differences', converted, 'W2 changes', changed, flush=True)
    if misses:
        raise SystemExit('activation differential failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'trace', 'curve'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    args = parser.parse_args()
    if args.curve.stat().st_size != 32640*4:
        parser.error('expected 32640 nonnegative BF16 codes')
    table = np.fromfile(args.curve, '<f4')
    if not np.isfinite(table).all() or (table < 0).any() or (table > 256).any():
        parser.error('invalid clamped square')
    if np.any(table.view(np.uint32) & 0xffff):
        parser.error('expected BF16 activation outputs')
    curve_deltas(table)
    compare(reader(args.root), args.trace, table, turns=args.turns)
