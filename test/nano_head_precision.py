# SPDX-License-Identifier: Apache-2.0
"""Isolate optional MXFP8 weight rounding at the vocabulary projection.

Keep activations, vector FP32 reduction order and all captured upstream
streams fixed. This is neither a decoder nor a simulation of Q8_1 inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN
from nano_connected import dynamic, mix, norm, reader
from nano_logits import describe
from nano_profile_delta import capture, vector_gate


def rounded_head(read, inputs, native):
    if (inputs.ndim != 2 or not inputs.size or inputs.shape[1] % 256 or
            native.ndim != 2 or len(native) != len(inputs) or native.shape[1] < 10):
        raise ValueError('incompatible readout shapes')
    candidate = np.empty(native.shape, dtype=np.float64)
    for start in range(0, native.shape[1], 256):
        rows = slice(start, min(start + 256, native.shape[1]))
        w = read('output.weight', rows)
        if w.shape != (rows.stop - rows.start, inputs.shape[1]):
            raise ValueError('incompatible vocabulary slice')
        # Verify the original schedule on every logit before reporting
        # any change. Share each rounded block across all positions.
        for x, observed in zip(inputs, native):
            np.testing.assert_array_equal(vector_gate(w, x), observed[rows])
        converted = dynamic(w)
        for x, out in zip(inputs, candidate):
            out[rows] = vector_gate(converted, x)
    return candidate


def compare(read, fixtures):
    last = max(i for i, kind in enumerate(PATTERN) if kind in 'M*')
    params = read('wide_residual_readout.read_logit')
    gain = read('norm.weight')
    inputs, logits, labels = [], [], []
    for name, path, count in fixtures:
        trace = capture(path, positions=count)[0]
        for pos in range(count):
            streams = trace[pos, last]['streams'].astype(np.float64).reshape(3, 3072)
            inputs.append(norm(mix(streams, params), gain))
            logits.append(trace[pos, 'final']['logits'].astype(np.float64))
            labels.append((name, pos))
    rounded = rounded_head(read, np.stack(inputs), np.stack(logits))
    for (name, pos), ref, trial in zip(labels, logits, rounded):
        print(json.dumps(dict(fixture=name, position=pos, **describe(ref, trial)), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('directory', type=Path, help='verified five, literal and turns .bin captures')
    args = parser.parse_args()
    compare(reader(args.root), [(name, args.directory/(name + '.bin'), count)
                                for name, count in [('five', 5), ('literal', 5), ('turns', 26)]])
