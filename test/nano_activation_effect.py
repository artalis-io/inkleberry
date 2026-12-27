# SPDX-License-Identifier: Apache-2.0
"""Replay the captured Mistral dense activation table on the ordered trace."""
import argparse
from pathlib import Path

import numpy as np

from nano_connected import dynamic, reader, scaled
from nano_ordered import activate
from nano_profile_delta import capture


def compare(read, path, table):
    blocks, digest = capture(path)
    print(digest, flush=True)
    total = misses = changed = 0
    for (pos, layer), x in blocks.items():
        if 'activation' not in x:
            continue
        base = f'layers.{layer}.shared_experts.' if 'ids' in x else f'layers.{layer+1}.ffn.ffn.'
        hidden = scaled(read, base+'w1', x['feed'].astype(np.float64))
        expected = activate(hidden)
        np.testing.assert_array_equal(expected, x['activation'])
        indices = np.maximum(0, hidden).astype(np.float32).view(np.uint32) >> 16
        actual = table[indices].astype(np.float64)
        total += len(actual)
        where = np.flatnonzero(actual != expected)
        if not len(where):
            continue
        misses += len(where)
        values = dynamic(actual)
        difference = int(np.count_nonzero(values != dynamic(expected)))
        if difference:
            np.testing.assert_array_equal(scaled(read, base+'w2', expected), x['shared'])
            result = scaled(read, base+'w2', actual)
            changed += int(np.count_nonzero(result != x['shared']))
        print(pos, layer, len(where), 'codes', np.unique(indices[where]), 'after MXFP8',
              difference, 'cumulative W2 changes', changed, flush=True)
    print('values', total, 'activation differences', misses, 'W2 changes', changed, flush=True)
    if misses:
        raise SystemExit('activation differential failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'trace', 'curve'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.curve.stat().st_size != 32640*4:
        parser.error('expected 32640 nonnegative BF16 codes')
    table = np.fromfile(args.curve, '<f4')
    if not np.isfinite(table).all() or (table < 0).any() or (table > 256).any():
        parser.error('invalid clamped square')
    compare(reader(args.root), args.trace, table)
