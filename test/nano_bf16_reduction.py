# SPDX-License-Identifier: Apache-2.0
"""Adjudicate BF16 projection changes on identical captured operands."""
import argparse
import json
from decimal import Inexact, localcontext
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN
from nano_connected import mix, norm, ordered, reader
from nano_logits import describe
from nano_real import bf
from nano_gate_rounding import bracket
from nano_profile_delta import capture, vector_gate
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


def replay_projection(read, key, x, observed, *, vector):
    """Compare only differing BF16 decisions with once-rounded exact dots."""
    counts = dict(rows=len(observed), serial=0, tree=0, neither=0)
    for start in range(0, len(observed), 512):
        rows = slice(start, min(start+512, len(observed)))
        w = read(key, rows)
        tree = bf(vector_gate(w, x))
        serial = bf(ordered(w, x))
        np.testing.assert_array_equal(tree if vector else serial, observed[rows])
        for i in np.flatnonzero(tree != serial):
            # Also check the batched emulation against the scalar one.
            a, b, exact = evaluate(w[i], x)
            if nearest_bf16(a) != serial[i] or nearest_bf16(b) != tree[i]:
                raise ValueError('inconsistent reduction replay')
            target = nearest_bf16(exact)
            which = 'serial' if serial[i] == target else 'tree' if tree[i] == target else 'neither'
            counts[which] += 1
    return counts


def projections(read, traces):
    for vector, trace in enumerate(traces):
        for (pos, layer), block in trace.items():
            def check(name, source, expected):
                key = f'layers.{layer}.{name}.weight'
                counts = replay_projection(read, key, block[source], expected, vector=bool(vector))
                print(json.dumps(dict(position=pos, layer=layer, vector_input=bool(vector),
                                      projection=name, **counts)), flush=True)
            if 'projected' in block:
                for part, values in zip('qkv', np.split(block['projected'], [3072, 12288])):
                    check('attention.w'+part, 'input', values)
                check('attention.wo', 'gated', block['update'])
            if 'latent' in block:
                check('routed_expert_down_proj', 'shortcut', block['latent'])
                check('routed_expert_up_proj', 'norm', block['up'])


def replay_head(read, x, observed, *, vector):
    """Check all native logits before attributing any change to the head."""
    serial = np.empty(observed.size, np.float64)
    tree = np.empty_like(serial)
    for start in range(0, observed.size, 512):
        rows = slice(start, min(start+512, observed.size))
        w = read('output.weight', rows)
        tree[rows] = vector_gate(w, x)
        serial[rows] = ordered(w, x)
    np.testing.assert_array_equal(tree if vector else serial, observed)
    return describe(serial, tree)


def readout(read, traces, positions):
    # The normalized input isn't captured. Reconstruct from the last
    # captured write and require exact agreement on the entire vocabulary.
    last = max(i for i, kind in enumerate(PATTERN) if kind in 'M*')
    params = read('wide_residual_readout.read_logit')
    gain = read('norm.weight')
    for pos in range(positions):
        for vector, trace in enumerate(traces):
            streams = trace[pos, last]['streams'].astype(np.float64).reshape(3, 3072)
            x = norm(mix(streams, params), gain)
            metrics = replay_head(read, x, trace[pos, 'final']['logits'], vector=bool(vector))
            print(json.dumps(dict(position=pos, vector_input=bool(vector), **metrics),
                             allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('ordered', type=Path)
    parser.add_argument('octet', type=Path)
    parser.add_argument('--turns', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--projections', action='store_true',
                       help='verify captured GDP and latent BF16 projections')
    modes.add_argument('--readout', action='store_true',
                        help='cross the final reductions on both captured stream inputs')
    args = parser.parse_args()
    traces = [capture(path, positions=26 if args.turns else 5)[0]
              for path in (args.ordered, args.octet)]
    if args.projections:
        projections(reader(args.root), traces)
    elif args.readout:
        readout(reader(args.root), traces, 26 if args.turns else 5)
    else:
        isolate(reader(args.root), *traces)
