# SPDX-License-Identifier: Apache-2.0
"""Isolate the local effect of switching experts on the wide path's inputs."""
import argparse
from pathlib import Path

import numpy as np

from nano_connected import bf, norm, ordered, reader, write
from nano_ordered import device_profile
from nano_profile_delta import capture
from nano_real import mxfp4


def probe(read, ordered_trace, wide_trace):
    a, b = [capture(path)[0] for path in (ordered_trace, wide_trace)]
    profile = device_profile()
    for (pos, layer), x in a.items():
        y = b[pos, layer]
        if 'ids' not in x or set(x['ids']) == set(y['ids']):
            continue

        def get(name):
            return read(f'layers.{layer}.'+name)

        scores = profile.logistic(y['gate'])
        ranks = scores+get('router_biases').astype(np.float32)
        bank = dict(zip(y['ids'], y['individual'].reshape(10, 768), strict=True))
        before = b[pos, max(i for t, i in b if t == pos and i != 'final' and i < layer)]
        mixed = write(get, 'attention', before['streams'].astype(np.float64).reshape(3, 3072),
                      y['update'].astype(np.float64))
        up = get('routed_expert_up_proj.weight')

        def inject(ids):
            values = np.stack([bank[i] for i in ids]).astype(np.float64)
            weight = np.float32(3.16)*(scores[ids]/np.cumsum(scores[ids], dtype=np.float32)[-1])
            total = bf(ordered(values.T, weight.astype(np.float64)))
            normalized = norm(total, get('routed_expert_norm.weight'))
            expanded = bf(ordered(up, normalized))
            streams = write(get, 'ffn', mixed, expanded+y['shared']).ravel()
            return expanded, streams

        baseline, original = inject(y['ids'])
        np.testing.assert_array_equal(baseline, y['up'])
        np.testing.assert_array_equal(original, y['streams'])
        # Keep the wide ranking within the imposed set. Keep common experts
        # and the shortcut fixed. Evaluate only the missing experts anew.
        for i in set(x['ids'])-set(bank):
            prefix = f'experts.{i}.'
            first = bf(ordered(mxfp4(get, prefix+'w1'), y['latent'].astype(np.float64)))
            active = profile.activate(first, routed=True)
            bank[i] = bf(ordered(mxfp4(get, prefix+'w2'), active))
        ids = np.asarray(sorted(x['ids'], key=lambda i: (-ranks[i], int(i))))
        changed, result = inject(ids)
        print(pos, layer, float(abs(baseline-changed).max()), float(abs(original-result).max()),
              int(np.count_nonzero(original != result)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'wide'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(reader(args.root), args.ordered, args.wide)
