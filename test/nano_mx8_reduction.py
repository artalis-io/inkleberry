# SPDX-License-Identifier: Apache-2.0
"""Cross MXFP8 accumulation schedules on captured layer inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_connected import dynamic, ordered, reader
from nano_ordered import activate
from nano_profile_delta import capture
from nano_real import bf, fp8


def reductions(w, scales, x):
    """Use the independent E4M3 codebook, including midpoint ties."""
    if (w.ndim != 2 or not w.size or w.shape[1] % 32 or x.shape != (w.shape[1],)
            or scales.shape != (len(w), w.shape[1]//32)
            or not all(np.isfinite(a).all() for a in (w, scales, x))):
        raise ValueError('invalid MXFP8 operands')
    weights = fp8(w.reshape(-1, 32), scales.reshape(-1, 1)).reshape(w.shape)
    serial = ordered(weights, x)
    # The kernel accumulates the *unscaled* weight products for each
    # group before applying its E8M0 multiplier. Check every product
    # including rescaling before simulating FMA by separate FP32 adds.
    def product(a, b):
        exact = a.astype(np.float64)*b
        rounded = exact.astype(np.float32)
        if not np.isfinite(rounded).all() or not np.array_equal(exact, rounded):
            raise ValueError('inexact MXFP8 product')
        return rounded
    groups = weights.reshape(len(w), -1, 32)
    raw = groups/scales[..., None]
    terms = product(raw, x.reshape(-1, 32))
    dots = np.cumsum(terms, axis=2, dtype=np.float32)[:, :, -1]
    partial = product(dots, scales)
    lanes = np.zeros((len(w), 32), dtype=np.float32)
    for start in range(0, partial.shape[1], 32):
        tile = partial[:, start:start+32]
        lanes[:, :tile.shape[1]] += tile
    while lanes.shape[1] > 1:
        lower, upper = np.split(lanes, 2, axis=1)
        lanes = lower+upper
    if not np.isfinite(serial).all() or not np.isfinite(lanes).all():
        raise ValueError('nonfinite MXFP8 projection')
    return bf(serial), bf(lanes[:, 0])


def projection(read, key, x, observed, transform, vector):
    x = dynamic(x.astype(np.float64))
    outputs = np.empty((2, observed.size), dtype=np.float64)
    for start in range(0, observed.size, 256):
        rows = slice(start, min(start+256, observed.size))
        outputs[:, rows] = reductions(read(key+'.weight', rows),
                                      read(key+'.qscale_weight', rows), x)
    # A cache scale can span rows. Apply the observation boundary only
    # once both complete projections are available.
    a, b = map(transform, outputs)
    np.testing.assert_array_equal(b if vector else a, observed)
    return dict(rows=observed.size, projected=int(np.count_nonzero(outputs[0] != outputs[1])),
                observed=int(np.count_nonzero(a != b)), max_abs=float(np.max(abs(a-b))))


def replay(read, traces):
    for vector, trace in enumerate(traces):
        for (pos, layer), block in trace.items():
            def check(key, src, dst, transform=lambda y: y):
                result = projection(read, key, block[src], block[dst], transform, bool(vector))
                print(json.dumps(dict(position=pos, vector_input=bool(vector), key=key,
                                      **result), allow_nan=False), flush=True)
            if 'query' in block:
                base = f'layers.{layer}.attention.'
                check(base+'wq', 'input', 'query')
                for kind in 'kv':
                    check(base+'w'+kind, 'input', kind, lambda y: dynamic(y, 128))
                check(base+'wo', 'attended', 'update')
            if 'feed' in block:
                base = (f'layers.{layer}.shared_experts.' if 'latent' in block else
                        f'layers.{layer+1}.ffn.ffn.')
                check(base+'w1', 'feed', 'activation', activate)
                check(base+'w2', 'activation', 'shared')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('ordered', type=Path)
    parser.add_argument('joint', type=Path)
    parser.add_argument('--turns', action='store_true')
    args = parser.parse_args()
    traces = [capture(path, positions=26 if args.turns else 5)[0]
              for path in (args.ordered, args.joint)]
    replay(reader(args.root), traces)
