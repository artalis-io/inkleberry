# SPDX-License-Identifier: Apache-2.0
"""Fixed first routed block. Supply three private five-position captures."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from nano_connected import dynamic, ordered, reader
from nano_ordered import activate
from nano_profile_delta import capture
from nano_real import bf, mxfp4


def reduction_bounds(terms):
    """Per-channel extrema over every serial BF16 addition order, starting at zero."""
    if terms.ndim != 2 or not 1 <= len(terms) <= 10 or not np.isfinite(terms).all():
        raise ValueError('invalid reduction terms')
    # For each possible last addend the rounded sum is monotone in the
    # preceding value. Only endpoints for each smaller subset are needed.
    limits = np.zeros((1 << len(terms), 2, terms.shape[1]))
    for mask in range(1, len(limits)):
        last = [i for i in range(len(terms)) if mask & (1 << i)]
        earlier = limits[[mask ^ (1 << i) for i in last]]
        candidates = bf(earlier + terms[last, None, :])
        limits[mask, 0] = candidates[:, 0].min(axis=0)
        limits[mask, 1] = candidates[:, 1].max(axis=0)
    return limits[-1]


def serial(terms):
    value = np.zeros(terms.shape[1])
    for term in terms:
        value = bf(value+term)
    return value


def check_bounds():
    terms = np.array([[256., -256.], [1., -1.], [-256., 256.], [0.5, 0.25]])
    sums = np.stack([serial(terms[list(order)]) for order in permutations(range(4))])
    if not np.all(sums.max(axis=0) > sums.min(axis=0)):
        raise ValueError('insensitive cancellation fixture')
    np.testing.assert_array_equal(reduction_bounds(terms), [sums.min(axis=0), sums.max(axis=0)])


def projections(get, ids, latent):
    rows = {name: [] for name in ('ordered', 'w1', 'w2', 'both', 'fp32')}
    raw = []
    rounded = dynamic(latent)
    for expert in ids:
        base = f'experts.{expert}.'
        w1 = mxfp4(get, base+'w1')
        w2 = mxfp4(get, base+'w2')
        first = ordered(w1, latent)
        first8 = ordered(w1, rounded)
        hidden = activate(bf(first), routed=True)
        hidden8 = activate(bf(first8), routed=True)
        # Evaluate the real-valued clamp first, then round the product
        # and square separately to binary32 before codebook search.
        f = np.maximum(0., 16*np.tanh(first8/16)).astype(np.float32)
        variants = dict(ordered=hidden, w1=hidden8, w2=dynamic(hidden),
                        both=dynamic(hidden8), fp32=dynamic(np.square(f).astype(np.float64)))
        for name, vector in variants.items():
            output = ordered(w2, vector)
            if name == 'fp32':
                raw.append(output)
            rows[name].append(bf(output))
    return {k: np.stack(v) for k, v in rows.items()}, np.stack(raw)


def shared_prefix(traces):
    for key, block in traces[0].items():
        for name, value in block.items():
            if name == 'individual':
                return key, block
            for other in traces[1:]:
                np.testing.assert_array_equal(value, other[key][name], err_msg=f'{key} {name}')
    raise ValueError('missing routed expert block')


def compare(read, paths):
    traces = [capture(path)[0] for path in paths]
    key, block = shared_prefix(traces)
    print('first expert block', key)

    def get(name):
        return read(f'layers.{key[1]}.'+name)

    rows, raw = projections(get, block['ids'], block['latent'].astype(np.float64))
    weights = block['weights'].astype(np.float64)
    sums = {name: bf(ordered(values.T, weights)) for name, values in rows.items()}
    for name, trace in zip(('ordered', 'both', 'fp32'), traces, strict=True):
        np.testing.assert_array_equal(rows[name].ravel(), trace[key]['individual'], err_msg=name)
        np.testing.assert_array_equal(sums[name], trace[key]['sum'], err_msg=name)
    # Apply route weights before rounding W2. Keep the ordered matrix
    # products fixed while varying only the final BF16 addition order.
    terms = bf(raw*weights[:, None])
    lo, hi = reduction_bounds(terms)
    forward, reverse = serial(terms), serial(terms[::-1])
    print('order-sensitive', np.count_nonzero(lo != hi), 'max span', (hi-lo).max(),
          'forward vs reverse', np.count_nonzero(forward != reverse))
    baseline = sums['fp32']
    print('outside envelope', np.count_nonzero((baseline < lo) | (baseline > hi)),
          'forward vs FP32', np.count_nonzero(forward != baseline))
    for name in ('w1', 'w2', 'both', 'fp32'):
        ref = 'both' if name == 'fp32' else 'ordered'
        for label, vectors in [('individual', rows), ('sum', sums)]:
            delta = abs(vectors[name]-vectors[ref])
            print(ref, name, label, np.count_nonzero(delta), delta.size, delta.max(), delta.mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'a8', 'a8_f32'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check_bounds()
    compare(reader(args.root), [args.ordered, args.a8, args.a8_f32])
