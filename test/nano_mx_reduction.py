# SPDX-License-Identifier: Apache-2.0
"""Cross MXFP8 and routed MXFP4 reductions on fixed captured inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_connected import dynamic, ordered, reader
from nano_ordered import activate
from nano_profile_delta import capture
from nano_real import bf, fp8, mxfp4


def reductions(w, scales, x):
    """Use the independent E4M3 codebook, including midpoint ties."""
    if (w.ndim != 2 or not w.size or w.shape[1] % 32 or x.shape != (w.shape[1],)
            or scales.shape != (len(w), w.shape[1]//32)
            or not all(np.isfinite(a).all() for a in (w, scales, x))):
        raise ValueError('invalid MXFP8 operands')
    weights = fp8(w.reshape(-1, 32), scales.reshape(-1, 1)).reshape(w.shape)
    return grouped(weights, scales, x, x, 32)


def grouped(weights, scales, serial_x, tree_x, width, *, raw_output=False):
    if (width not in (8, 32) or weights.ndim != 2 or not weights.size
            or weights.shape[1] % 32 or scales.shape != (len(weights), weights.shape[1]//32)
            or serial_x.shape != (weights.shape[1],) or tree_x.shape != serial_x.shape):
        raise ValueError('incompatible MX groups')
    serial = ordered(weights, serial_x)
    # The kernel accumulates the *unscaled* weight products for each
    # group before applying its E8M0 multiplier. Check every product
    # including rescaling before simulating FMA by separate FP32 adds.
    def product(a, b):
        exact = a.astype(np.float64)*b
        rounded = exact.astype(np.float32)
        if not np.isfinite(rounded).all() or not np.array_equal(exact, rounded):
            raise ValueError('inexact MX product')
        return rounded
    groups = weights.reshape(len(weights), -1, 32)
    raw = groups/scales[..., None]
    terms = product(raw, tree_x.reshape(-1, 32))
    dots = np.cumsum(terms, axis=2, dtype=np.float32)[:, :, -1]
    partial = product(dots, scales)
    lanes = np.zeros((len(weights), width), dtype=np.float32)
    for start in range(0, partial.shape[1], width):
        tile = partial[:, start:start+width]
        lanes[:, :tile.shape[1]] += tile
    while lanes.shape[1] > 1:
        lower, upper = np.split(lanes, 2, axis=1)
        lanes = lower+upper
    if not np.isfinite(serial).all() or not np.isfinite(lanes).all():
        raise ValueError('nonfinite MX projection')
    if raw_output:
        return serial, lanes[:, 0].astype(np.float64)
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


def expert_projection(read, key, serial_x, tree_x, width):
    # Reuse the independent low-nibble-first decoder, including its
    # rejection of reserved E8M0. Keep the two W1 activations distinct.
    scales = read(key+'.weight_scale')
    packed = read(key+'.weight')
    if packed.ndim != 2 or packed.shape != (len(scales), serial_x.size//2):
        raise ValueError('incompatible packed expert')
    data = {key+'.weight': packed, key+'.weight_scale': scales}
    decoded = mxfp4(data.__getitem__, key)
    return grouped(decoded, np.exp2(scales.astype(np.float64)-127), serial_x, tree_x, width)


def experts(read, layer, block, vector, activation=activate):
    latent = block['latent'].astype(np.float64)
    ids = block['ids']
    rows = block['individual'].reshape(len(ids), -1)
    pairs = []
    changes = 0
    for slot, expert in enumerate(ids):
        base = f'layers.{layer}.experts.{expert}.'
        first = expert_projection(read, base+'w1', latent, latent, 8)
        a, b = [activation(x, routed=True) for x in first]
        changes += int(np.count_nonzero(a != b))
        second = expert_projection(read, base+'w2', a, b, 32)
        np.testing.assert_array_equal(second[int(vector)], rows[slot])
        pairs.append(second)
    serial, tree = np.stack(pairs, axis=1)
    # Weight products are explicitly FP32, in the captured top-k order.
    sums = [bf(ordered(row.T, block['weights'])) for row in (serial, tree)]
    np.testing.assert_array_equal(sums[int(vector)], block['sum'])
    return dict(experts=len(ids), hidden=changes,
                individual=int(np.count_nonzero(serial != tree)),
                aggregated=int(np.count_nonzero(sums[0] != sums[1])))


def replay_experts(read, traces):
    for vector, trace in enumerate(traces):
        for (pos, layer), block in trace.items():
            if 'latent' in block:
                result = experts(read, layer, block, bool(vector))
                print(json.dumps(dict(position=pos, vector_input=bool(vector), layer=layer,
                                      **result)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('ordered', type=Path)
    parser.add_argument('joint', type=Path)
    parser.add_argument('--turns', action='store_true')
    parser.add_argument('--experts', action='store_true',
                        help='cross the MXFP4 pair with fixed routes, weights and latent inputs')
    args = parser.parse_args()
    traces = [capture(path, positions=26 if args.turns else 5)[0]
              for path in (args.ordered, args.joint)]
    (replay_experts if args.experts else replay)(reader(args.root), traces)
