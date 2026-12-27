# SPDX-License-Identifier: Apache-2.0
"""Fixed first routed block. Supply three private five-position captures."""
import argparse
from pathlib import Path

import numpy as np

from nano_connected import dynamic, ordered, reader
from nano_ordered import activate
from nano_profile_delta import capture
from nano_real import bf, mxfp4


def projections(get, ids, latent):
    rows = {name: [] for name in ('ordered', 'w1', 'w2', 'both', 'fp32')}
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
            rows[name].append(bf(ordered(w2, vector)))
    return {k: np.stack(v) for k, v in rows.items()}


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

    rows = projections(get, block['ids'], block['latent'].astype(np.float64))
    weights = block['weights'].astype(np.float64)
    sums = {name: bf(ordered(values.T, weights)) for name, values in rows.items()}
    for name, trace in zip(('ordered', 'both', 'fp32'), traces, strict=True):
        np.testing.assert_array_equal(rows[name].ravel(), trace[key]['individual'], err_msg=name)
        np.testing.assert_array_equal(sums[name], trace[key]['sum'], err_msg=name)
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
    compare(reader(args.root), [args.ordered, args.a8, args.a8_f32])
