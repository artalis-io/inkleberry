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
from nano_mx_reduction import grouped
from nano_profile_delta import capture, vector_gate


def rounded_head(read, inputs, native, packed=None):
    if (inputs.ndim != 2 or not inputs.size or inputs.shape[1] % 256 or
            native.ndim != 2 or len(native) != len(inputs) or native.shape[1] < 10):
        raise ValueError('incompatible readout shapes')
    if packed is not None and packed.shape != native.shape:
        raise ValueError('incompatible packed logits')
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
        if packed is not None:
            peaks = abs(w.reshape(len(w), -1, 32)).max(axis=2)
            scales = np.exp2(np.ceil(np.log2(np.where(peaks == 0, 448, peaks)/448)))
            if np.any(scales < 2.0**-126):
                raise ValueError('unsupported weight scale')
        for i, (x, out) in enumerate(zip(inputs, candidate)):
            out[rows] = vector_gate(converted, x)
            if packed is not None:
                # The MX kernel keeps FP32 output and folds 32-value dots.
                _, actual = grouped(converted, scales, x, x, 32, raw_output=True)
                np.testing.assert_array_equal(actual, packed[i, rows])
    return candidate


def compare(read, fixtures, trial_dir=None):
    last = max(i for i, kind in enumerate(PATTERN) if kind in 'M*')
    params = read('wide_residual_readout.read_logit')
    gain = read('norm.weight')
    inputs, logits, labels, trial = [], [], [], []
    for name, path, count in fixtures:
        trace = capture(path, positions=count)[0]
        if trial_dir is not None:
            other = capture(trial_dir/path.name, positions=count)[0]
            if trace.keys() != other.keys():
                raise ValueError('capture topology changed')
            for key, block in trace.items():
                if key[1] == 'final':
                    continue
                for field, a in block.items():
                    if a.tobytes() != other[key][field].tobytes():
                        raise ValueError(f'upstream change at {name} {key} {field}')
            trial.extend(other[pos, 'final']['logits'].astype(np.float64) for pos in range(count))
        for pos in range(count):
            streams = trace[pos, last]['streams'].astype(np.float64).reshape(3, 3072)
            inputs.append(norm(mix(streams, params), gain))
            logits.append(trace[pos, 'final']['logits'].astype(np.float64))
            labels.append((name, pos))
    rounded = rounded_head(read, np.stack(inputs), np.stack(logits), np.stack(trial) if trial else None)
    for i, ((name, pos), ref, weight_only) in enumerate(zip(labels, logits, rounded)):
        metrics = describe(ref, weight_only)
        if trial:
            metrics.update(packed=describe(ref, trial[i]), schedule=describe(weight_only, trial[i]))
        print(json.dumps(dict(fixture=name, position=pos, **metrics), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('directory', type=Path, help='verified five, literal and turns .bin captures')
    parser.add_argument('--packed', type=Path, help='optional MXFP8 head capture directory')
    args = parser.parse_args()
    compare(reader(args.root), [(name, args.directory/(name + '.bin'), count)
                                for name, count in [('five', 5), ('literal', 5), ('turns', 26)]], args.packed)
