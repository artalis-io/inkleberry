# SPDX-License-Identifier: Apache-2.0
"""Replay resident GDP input packing, convolution and state on private traces."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nano_connected import bf, dynamic, ordered, reader
from nano_mx_reduction import grouped
from nano_ordered import device_profile
from nano_profile_delta import capture, vector_gate


def packed_rows(weights, inputs):
    """Fixed BF16 activations, calibrated E4M3 weights and BF16 writeback."""
    if (weights.ndim != 2 or inputs.ndim != 2 or not weights.size or not inputs.size
            or weights.shape[1] != inputs.shape[1] or weights.shape[1] % 32):
        raise ValueError('incompatible GDP rows')
    for operand in (weights, inputs):
        if not np.isfinite(operand).all() or not np.array_equal(bf(operand), operand):
            raise ValueError('expected finite BF16')
    peaks = abs(weights.reshape(len(weights), -1, 32)).max(axis=2)
    scales = np.exp2(np.ceil(np.log2(np.where(peaks == 0, 448, peaks)/448)))
    if np.any(scales < 2.0**-126):
        raise ValueError('unsupported weight scale')
    converted = dynamic(weights)
    return np.stack([grouped(converted, scales, x, x, 32)[1] for x in inputs])


def isolate_first(read, baseline, trial):
    """Cross the reduction with rounded weights at the first common input."""
    np.testing.assert_array_equal(baseline['input'], trial['input'])
    x = baseline['input'].astype(np.float64)
    native, rounded, packed = [], [], []
    for name, count in [('q', 3072), ('k', 9216), ('v', 4608)]:
        for i in range(0, count, 512):
            w = read('layers.0.attention.w'+name+'.weight', slice(i, i+512))
            native.extend(bf(vector_gate(w, x)))
            rounded.extend(bf(vector_gate(dynamic(w), x)))
            packed.extend(packed_rows(w, x[None, :])[0])
    np.testing.assert_array_equal(native, baseline['projected'])
    np.testing.assert_array_equal(packed, trial['projected'])

    def errors(a, b):
        diff = abs(np.subtract(a, b))
        return dict(changed=int(np.count_nonzero(diff)), maximum=float(diff.max()),
                    mean=float(diff.mean()))

    return dict(weight=errors(native, rounded), reduction=errors(rounded, packed),
                combined=errors(native, packed))


def check_layer(read, layer, sequences):
    def weight(name, rows=slice(None)):
        return read(f'layers.{layer}.attention.'+name, rows)

    blocks = [block for seq in sequences for block in seq]
    inputs = np.stack([block['input'] for block in blocks]).astype(np.float64)
    observed = np.stack([block['projected'] for block in blocks])
    projections = {}
    start = 0
    for name, count in [('q', 3072), ('k', 9216), ('v', 4608), ('o_gate', 1536)]:
        result = np.empty((len(inputs), count))
        for i in range(0, count, 512):
            rows = slice(i, i+512)
            result[:, rows] = packed_rows(weight('w'+name+'.weight', rows), inputs)
        if name == 'o_gate':
            projections[name] = result
        else:
            np.testing.assert_array_equal(result, observed[:, start:start+count])
            start += count
    for name in ('_beta', '_decay'):
        matrix = weight('w'+name+'.weight')
        projections[name] = np.stack([bf(vector_gate(matrix, x)) for x in inputs])

    taps = np.vstack([weight(i+'_conv1d.weight') for i in 'qkv'])
    profile = device_profile()
    index = 0
    for sequence in sequences:
        history, bank = [], SimpleNamespace()
        for block in sequence:
            history.append(block['projected'].astype(np.float64))
            del history[:-4]
            pre = ordered(np.stack(history, axis=1), taps[:, -len(history):])
            conv = bf(pre*profile.logistic(pre))
            np.testing.assert_array_equal(conv, block['conv'])
            state, gate = profile.gated(conv, lambda key: projections[key][index], weight, bank)
            np.testing.assert_array_equal(state.ravel(), block['state'])
            np.testing.assert_array_equal(gate, block['gated'])
            index += 1
    return dict(layer=layer, positions=index, projected=index*start, state=index*24*64*128)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--baseline', type=Path, help='BF16 five-position trace')
    args = parser.parse_args()
    read = reader(args.root)
    traces = [(capture(args.directory/(name+'.bin'), positions=n)[0], n)
              for name, n in [('five', 5), ('literal', 5), ('turns', 26)]]
    if args.baseline:
        base = capture(args.baseline)[0]
        print(json.dumps(isolate_first(read, base[0, 0], traces[0][0][0, 0])), flush=True)
    for (pos, layer), block in traces[0][0].items():
        if pos == 0 and 'projected' in block:
            sequences = [[trace[i, layer] for i in range(n)] for trace, n in traces]
            print(json.dumps(check_layer(read, layer, sequences)), flush=True)
