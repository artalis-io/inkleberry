# SPDX-License-Identifier: Apache-2.0
"""Isolate the first literal stream mismatch with fixed residual operands."""
import argparse
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from nano_connected import reader, receive, write
from nano_ordered import device_profile
from nano_profile_delta import capture
from nano_real import LITERAL_TOKENS
from nano_state_rounding import nearest_bf16


def exact_writer(source, update, logit, retention):
    """No intermediate FP32 rounding. Compare the final BF16 at two precisions."""
    def evaluate(precision):
        with localcontext() as ctx:
            ctx.prec = precision
            gain = 2 / (1 + (-Decimal(float(logit))).exp())
            keep = 1 - Decimal('0.1') / (1 + Decimal(float(retention)).exp())
            return nearest_bf16(keep * Decimal(float(source)) + gain * Decimal(float(update)))

    result = evaluate(100)
    if evaluate(60) != result:
        raise ValueError('unresolved residual rounding')
    return result


def compare_write(read, name, streams, update):
    ordered = device_profile().writer(read, name, streams, update)
    wide = write(read, name, streams, update)
    prefix = name + '_connection.writer.'
    gain = read(prefix + 'write_logit')
    retention = read(prefix + 'discount.retention_logit')
    for row, col in np.argwhere(ordered != wide):
        exact = exact_writer(streams[row, col], update[col], gain[row], retention[row])
        print(name, 'stream', row, 'channel', col, 'ordered', ordered[row, col],
              'wide', wide[row, col], 'decimal', exact)
    return ordered, wide


def isolate(read, ordered, wide, mixed):
    # All three trajectories must start this block from identical streams.
    source = ordered[0, 0]['streams']
    np.testing.assert_array_equal(source, wide[0, 0]['streams'])
    np.testing.assert_array_equal(source, mixed[0, 0])
    for pos, token in enumerate(LITERAL_TOKENS):
        embedding = np.tile(read('tok_embeddings.weight', token), (3, 1))
        expected = receive(lambda k: read('layers.0.' + k), 'attention', embedding)
        for trace in (ordered, wide):
            np.testing.assert_array_equal(trace[pos, 0]['input'], expected)
    x, y = ordered[0, 2], wide[0, 2]
    for field in ('input', 'update', 'feed', 'shared'):
        np.testing.assert_array_equal(x[field], y[field])

    def attention(key):
        return read('layers.2.' + key)

    def feed(key):
        return read('layers.3.' + key)

    middle = compare_write(attention, 'attention', source.astype(np.float64).reshape(3, 3072),
                           x['update'].astype(np.float64))
    for first, streams in enumerate(middle):
        pair = compare_write(feed, 'ffn', streams, x['shared'].astype(np.float64))
        for second, result in enumerate(pair):
            flat = result.ravel()
            if first == second:
                np.testing.assert_array_equal(flat, (x, y)[first]['streams'])
            print('attention/ffn', first, second, 'changed vs ordered',
                  np.flatnonzero(flat != x['streams']).tolist()[:10],
                  'mixed misses', np.count_nonzero(flat != mixed[0, 1]))
    if np.array_equal(x['streams'], y['streams']):
        raise ValueError('expected distinct literal block outputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'wide', 'blocks'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    a, _ = capture(args.ordered)
    b, _ = capture(args.wide)
    blocks = np.fromfile(args.blocks, '<f4').reshape(len(LITERAL_TOKENS), 40, 9216)
    if not np.isfinite(blocks).all():
        raise ValueError('nonfinite mixed block')
    isolate(reader(args.root), a, b, blocks)
