# SPDX-License-Identifier: Apache-2.0
"""Compare two private captures. No checkpoint data is emitted."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_real import Trace
from mistral_layout import PATTERN


def fields(pattern, pos):
    for layer, kind in enumerate(pattern):
        if kind not in 'M*':
            continue
        yield layer, 'input', 3072
        if kind == 'M':
            yield layer, 'projected', 16896
            yield layer, 'conv', 16896
            yield layer, 'state', 24*64*128
            yield layer, 'gated', 1536
        else:
            for name, count in [('query', 4096), ('iq', 512), ('coeff', 4), ('index', 128),
                                ('k', 256), ('v', 256), ('selected', pos+1), ('attended', 4096)]:
                yield layer, name, count
        yield layer, 'update', 3072
        following = pattern[layer+1]
        if following in '-E':
            yield layer, 'feed', 3072
            yield layer, 'activation', 4096 if following == 'E' else 12288
            yield layer, 'shared', 3072
        if following == 'E':
            for name, count in [('shortcut', 3072), ('gate', 512), ('ids', 10), ('weights', 10),
                                ('latent', 768), ('individual', 7680), ('sum', 768), ('norm', 768),
                                ('up', 3072)]:
                yield layer, name, count
        yield layer, 'streams', 9216
    yield 'final', 'logits', 262144


def compare(pattern, cpu, device, count_tokens=2):
    for pos in range(count_tokens):
        for layer, name, count in fields(pattern, pos):
            dtype = '=u4' if name in ('ids', 'selected') else '=f4'
            expected = cpu.take(count, dtype=dtype)
            actual = device.take(count, dtype=dtype)
            key = f'{pos}.{layer}.{name}'
            limit = {'state': 2e-6, 'weights': 2e-7}.get(name, 0)
            device.check(key, actual, expected, limit)
            if device.results[key]['misses']:
                print(key, device.results[key], flush=True)
            if name == 'logits':
                def logprob(z):
                    s = z-z.max()
                    return s-np.log(np.exp(s).sum())

                ref = logprob(expected)
                kl = np.exp(ref) @ (ref-logprob(actual))
                a = np.argsort(-actual, kind='stable')[:10]
                b = np.argsort(-expected, kind='stable')[:10]
                device.check(f'{pos}.top', a, b)
                print(pos, 'greedy', a[0], b[0], 'top10 overlap', len(set(a) & set(b)),
                      'KL', float(kl), flush=True)
    if cpu.stream.read(1):
        raise ValueError('unexpected scalar trace suffix')
    device.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('params', type=Path)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('device', type=Path)
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    extent.add_argument('--five', action='store_true')
    args = parser.parse_args()
    if args.cpu.samefile(args.device):
        parser.error('expected distinct reference and device files')
    pattern = json.loads(args.params.read_bytes())['hybrid_layer_pattern']
    if pattern != PATTERN:
        parser.error('unexpected topology')
    with args.cpu.open('rb') as cpu, args.device.open('rb') as device:
        compare(pattern, Trace(cpu), Trace(device), 26 if args.turns else 5 if args.five else 2)
