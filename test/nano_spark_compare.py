# SPDX-License-Identifier: Apache-2.0
"""Validate the external teacher-forced stream and compare all block endpoints."""
import argparse
import contextlib
import json
from pathlib import Path
import sys

import numpy as np

from nano_connected import reader
from nano_compare_device import PATTERN
from nano_logits import describe
from nano_profile_delta import capture, delta


def values(stream, count, fp32):
    data = np.fromfile(stream, '<f4' if fp32 else '<u2', count=count)
    if not fp32:
        data = (data.astype(np.uint32) << 16).view(np.float32)
    if data.size != count or not np.isfinite(data).all():
        raise ValueError('missing or nonfinite capture')
    return data


def tap(stream, name, count, fp32=False):
    if stream.readline(100) != f'{name} {int(fp32)} {count}\n'.encode():
        raise ValueError('unexpected tap at '+name)
    return values(stream, count, fp32)


def load(stream, read, early=None):
    ordinary = values(stream, 5*262144, True).reshape(5, -1)
    blocks = {}
    observed = []
    for pos, token in enumerate((1, 42, 17, 42, 2047)):
        np.testing.assert_array_equal(tap(stream, 'prefill_embed', 3072),
                                      read('tok_embeddings.weight', token))
        if early is not None:
            early.append({name: tap(stream, 'first_'+name, size, name == 'state')
                          for name, size in [('input', 3072), ('projection', 18432),
                                             ('ab', 96), ('state', 196608),
                                             ('gated', 1536), ('update', 3072)]})
        block = -1
        for layer, letter in enumerate(PATTERN):
            block += int(letter in 'M*')
            op = {'M': 'gdp', '*': 'dsa', '-': 'dense', 'E': 'moe'}[letter]
            row = tap(stream, f'prefill_block{block:02d}_after_{op}', 9216)
            if early is not None and layer == 0:
                early[-1]['after_gdp'] = row
            if layer+1 == len(PATTERN) or PATTERN[layer+1] in 'M*':
                blocks[pos, layer if letter in 'M*' else layer-1] = row
        np.testing.assert_array_equal(tap(stream, 'prefill_final_streams', 9216), row)
        tap(stream, 'prefill_final_norm', 3072)
        logits = tap(stream, 'prefill_logits_last', 262144, True)
        np.testing.assert_array_equal(logits, values(stream, 262144, True))
        observed.append(logits)
    repeated = values(stream, 5*262144, True).reshape(5, -1)
    if len(blocks) != 200 or stream.read(1):
        raise ValueError('incorrect capture extent')
    return ordinary, observed, repeated, blocks


def compare(left, right):
    return [describe(x.astype(np.float64), y.astype(np.float64))
            for x, y in zip(left, right, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('external', type=Path)
    parser.add_argument('traces', nargs='+', type=Path)
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr), args.external.open('rb') as stream:
        ordinary, tapped, repeated, blocks = load(stream, reader(args.root))
    report = dict(repeat=compare(ordinary, repeated), instrumentation=compare(ordinary, tapped),
                  fifth=[[int(i), float(ordinary[-1, i])] for i in
                         np.argsort(-ordinary[-1], kind='stable')[:10]], profiles=[])
    for path in args.traces:
        native, digest = capture(path)
        logits = [native[p, 'final']['logits'] for p in range(5)]
        changes = [dict(pos=p, layer=k, delta=delta(row, native[p, k]['streams']))
                   for (p, k), row in blocks.items()]
        report['profiles'].append(dict(sha256=digest, streams=changes,
                                       logits=compare(ordinary, logits)))
    print(json.dumps(report, allow_nan=False))
    if not np.array_equal(ordinary, repeated):
        raise ValueError('ordinary reset mismatch')


if __name__ == '__main__':
    main()
