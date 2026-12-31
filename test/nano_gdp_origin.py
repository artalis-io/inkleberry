# SPDX-License-Identifier: Apache-2.0
"""Counterfactuals for position zero, before any expert membership change."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from nano_connected import bf, ordered, reader, sigmoid, write
from nano_ordered import device_profile
from nano_profile_delta import capture


def dot(a, b):
    # Preserve the intervention dtype through both products and additions.
    return np.cumsum(a*b, axis=-1, dtype=a.dtype)[..., -1]


def origin(read, left, right):
    a, b = [capture(path)[0] for path in (left, right)]
    x, y = a[0, 38], b[0, 38]
    for name in ('input', 'conv', 'projected'):
        np.testing.assert_array_equal(x[name], y[name])
    np.testing.assert_array_equal(a[0, 36]['streams'], b[0, 36]['streams'])
    profile = device_profile()

    def layer(name):
        return read('layers.38.'+name)

    def w(name):
        return layer('attention.'+name)

    def project(name):
        return bf(ordered(w('w'+name+'.weight'), x['input'].astype(np.float64)))

    q, k, v = np.split(x['conv'].astype(np.float64), [3072, 12288])
    q = q.reshape(24, 128)
    k = k.reshape(24, 3, 128)
    v = v.reshape(24, 3, 64)
    beta = sigmoid(project('_beta')).reshape(24, 3)
    k /= np.sqrt(np.sum(k*k, axis=-1, keepdims=True)+1e-6)
    # First token has zero history, so decay cannot affect any entry.
    bank = np.zeros((24, 64, 128))
    for j in range(3):
        key = k[:, j, None, :]
        delta = v[:, j]-(bank*key).sum(axis=-1)
        bank += delta[:, :, None]*beta[:, j, None, None]*key
    np.testing.assert_array_equal(bank.astype(np.float32).ravel(), y['state'])
    states = [x['state'].reshape(bank.shape), bank]
    z = project('o_gate').reshape(24, 64)
    gain = w('o_norm.weight').reshape(24, 64)
    for state, query, norm in product((0, 1), repeat=3):
        dtype = np.float64 if query else np.float32
        vec = q.astype(dtype)
        vec *= (1/np.sqrt(dot(vec, vec)+dtype(1e-6)))[:, None]
        out = bf(dot(states[state].astype(dtype), vec[:, None, :])/dtype(np.sqrt(128)))
        if state == query == norm == 0:
            baseline = out
        np.testing.assert_array_equal(out, baseline)
        dtype = np.float64 if norm else np.float32
        gate = z.astype(dtype)
        gate *= sigmoid(gate) if norm else profile.logistic(gate)
        gated = gate*out.astype(dtype)
        inv = 1/np.sqrt(dot(gated, gated)/64+dtype(1e-5))
        result = bf(gated*inv[:, None]*gain.astype(dtype)).ravel()
        if state == query == norm:
            np.testing.assert_array_equal(result, (x, y)[norm]['gated'])
        print('bank/query/norm', state, query, norm, 'channel43', result[43],
              'different from ordered', int(sum(result != x['gated'])))
    # Split the gate (SiLU and multiplication), RMS reduction and final
    # scaling. Use a single shared readout at the BF16 boundary.
    for activation, rms, scale in product((np.float32, np.float64), repeat=3):
        value = z.astype(activation)
        sig = sigmoid(value) if activation == np.float64 else profile.logistic(value)
        gated = (out.astype(activation)*(value*sig)).astype(rms)
        inv = 1/np.sqrt(dot(gated, gated)/64+rms(1e-5))
        raw = gated.astype(scale)*inv[:, None].astype(scale)*gain.astype(scale)
        print('activation/rms/scale', activation.__name__, rms.__name__, scale.__name__,
              'raw', float(raw[0, 43]), 'bf16', bf(raw)[0, 43])
    streams = a[0, 36]['streams'].astype(np.float64).reshape(3, 3072)
    wo = w('wo.weight')
    for source, block in enumerate((x, y)):
        update = bf(ordered(wo, block['gated'].astype(np.float64)))
        np.testing.assert_array_equal(update, block['update'])
        for writer, fn in enumerate((profile.writer, write)):
            result = fn(layer, 'attention', streams, update).ravel()
            if source == writer:
                np.testing.assert_array_equal(result, block['streams'])
            print('update/writer', source, writer, 'different from ordered',
                  int(sum(result != x['streams'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'wide'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    origin(reader(args.root), args.ordered, args.wide)
