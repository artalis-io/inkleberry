# SPDX-License-Identifier: Apache-2.0
"""Locate first GDP differences on the initial teacher-forced token."""
import argparse
from pathlib import Path

import numpy as np

from nano_connected import bf, mix, norm, ordered, reader, receive, sigmoid, write
from nano_profile_delta import capture, delta
from nano_spark_compare import load


def audit(read, ordinary, instrumented, trace):
    early = []
    with ordinary.open('rb') as base, instrumented.open('rb') as extra:
        a = load(base, read)
        b = load(extra, read, early)
    # Report the common first token even if a later position fails.
    # Whole-sequence identity is still enforced below.
    for key in a[3]:
        if key[0] == 0:
            np.testing.assert_array_equal(a[3][key], b[3][key])
    for x, y in zip(a[:3], b[:3], strict=True):
        np.testing.assert_array_equal(x[0], y[0])

    def layer(name):
        return read('layers.0.'+name)

    native = capture(trace)[0][0, 0]
    upstream = early[0]
    streams = np.tile(read('tok_embeddings.weight', 1), (3, 1))
    logits = layer('attention_connection.reader.read_logit')
    mixed = bf(bf(sigmoid(logits)) @ streams)
    np.testing.assert_array_equal(mixed, mix(streams, logits))
    np.testing.assert_array_equal(norm(mixed, layer('attention_norm.weight')), native['input'])
    x = bf(mixed*layer('attention_norm.weight')/np.sqrt(np.mean(mixed**2)+1e-5))
    for label, block in [('native', native), ('external', upstream)]:
        print(label, 'input vs FP64', delta(x, block['input']))
        after = write(layer, 'attention', streams, block['update'].astype(np.float64))
        if label == 'external':
            print(label, 'GDP writer', delta(after.ravel(), block['after_gdp']))
        else:
            def feed(name):
                return read('layers.1.'+name)

            print(label, 'dense input', delta(receive(feed, 'ffn', after), native['feed']))
            endpoint = write(feed, 'ffn', after, native['shared'].astype(np.float64))
            print(label, 'combined writers', delta(endpoint.ravel(), native['streams']))

    def project(name, start, end, recorded):
        w = layer('attention.w'+name+'.weight')
        actual = upstream[recorded][start:end]
        ordered_native = bf(ordered(w, native['input'].astype(np.float64)))
        if end <= 16896 and recorded == 'projection':
            np.testing.assert_array_equal(ordered_native, native['projected'][start:end])
        exact_native = bf(w @ native['input'].astype(np.float64))
        exact_external = bf(w @ upstream['input'].astype(np.float64))
        print(name, 'native vs external', delta(ordered_native, actual),
              'vs FP64 on own input', delta(ordered_native, exact_native),
              delta(actual, exact_external))

    print('input', delta(native['input'], upstream['input']))
    for name, start, end in [('q', 0, 3072), ('k', 3072, 12288), ('v', 12288, 16896),
                             ('o_gate', 16896, 18432)]:
        project(name, start, end, 'projection')
    project('_decay', 0, 24, 'ab')
    project('_beta', 24, 96, 'ab')
    for key in ('state', 'gated', 'update'):
        print(key, delta(native[key], upstream[key]))
    w = layer('attention.wo.weight')
    for label, block in [('native', native), ('external', upstream)]:
        print(label, 'output projection vs FP64',
              delta(bf(w @ block['gated'].astype(np.float64)), block['update']))

    for x, y in zip(a[:3], b[:3], strict=True):
        np.testing.assert_array_equal(x, y)
    for key, value in a[3].items():
        np.testing.assert_array_equal(value, b[3][key])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordinary', 'instrumented', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(reader(args.root), args.ordinary, args.instrumented, args.trace)
