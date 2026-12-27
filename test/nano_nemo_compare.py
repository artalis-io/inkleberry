# SPDX-License-Identifier: Apache-2.0
"""Report differences against a complete native trace without feeding values back."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_logits import block_deltas, describe, rows
from nano_profile_delta import capture


def route_deltas(path, native):
    if path.stat().st_size != 1400*4:
        raise ValueError('incorrect route extent')
    choices = np.fromfile(path, dtype='<i4').reshape(140, 10)
    ordered = [(key, row['ids']) for key, row in native.items() if 'ids' in row]
    for ((pos, layer), ids), other in zip(ordered, choices, strict=True):
        if len(set(other)) != 10 or min(other) < 0 or max(other) >= 512:
            raise ValueError('invalid reference expert IDs')
        yield dict(position=pos, layer=layer, slots=int(np.count_nonzero(ids != other)),
                   lost=sorted(map(int, set(ids)-set(other))),
                   gained=sorted(map(int, set(other)-set(ids))))


def report(native_path, folder):
    data, digest = capture(native_path)
    routes = list(route_deltas(folder/'routes.i32', data))
    blocks = list(block_deltas(folder/'blocks.f32', native_path))
    predictions = []
    for pos, ref in enumerate(rows(folder/'logits.f32', raw=True)):
        native = data[pos, 'final']['logits'].astype(np.float64)
        decision = describe(native, ref)
        decision['top'] = [[int(i), float(ref[i])] for i in np.argsort(-ref, kind='stable')[:10]]
        predictions.append(decision)
    return dict(native=digest, routes=routes, blocks=blocks, predictions=predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    result = report(args.native, args.folder)
    print(json.dumps(result, allow_nan=False))
    if (any(r['slots'] for r in result['routes']) or
            any(b['changes'] for b in result['blocks']) or
            any(d['max_abs'] for d in result['predictions'])):
        raise SystemExit('NeMo-method and native captures differ')
