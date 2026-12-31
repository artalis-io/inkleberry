# SPDX-License-Identifier: Apache-2.0
"""Report differences against a complete native trace without feeding values back."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_logits import block_deltas, describe, rows
from nano_profile_delta import capture
from nano_real import TURN_TOKENS


def route_deltas(path, native, *, positions=5):
    if path.stat().st_size != positions*28*10*4:
        raise ValueError('incorrect route extent')
    choices = np.fromfile(path, dtype='<i4').reshape(positions*28, 10)
    ordered = [(key, row['ids']) for key, row in native.items() if 'ids' in row]
    for ((pos, layer), ids), other in zip(ordered, choices, strict=True):
        if len(set(other)) != 10 or min(other) < 0 or max(other) >= 512:
            raise ValueError('invalid reference expert IDs')
        yield dict(position=pos, layer=layer, slots=int(np.count_nonzero(ids != other)),
                   lost=sorted(map(int, set(ids)-set(other))),
                   gained=sorted(map(int, set(other)-set(ids))))


def router_details(folder, data, routes, *, positions=5):
    path = folder/'router.f32'
    if path.stat().st_size != positions*28*1034*4:
        raise ValueError('incorrect router extent')
    rows = np.fromfile(path, dtype='<f4').reshape(positions*28, 1034)
    if not np.isfinite(rows).all():
        raise ValueError('nonfinite router capture')
    bias = rows[:, 512:1024].reshape(positions, 28, 512)
    if not np.all(bias == bias[0]):
        raise ValueError('router bias changed between positions')
    ids = np.fromfile(folder/'routes.i32', dtype='<i4').reshape(positions*28, 10)
    for record, row, other in zip(routes, rows, ids, strict=True):
        native = data[record['position'], record['layer']]
        logits, bias, weights = np.split(row.astype(np.float64), [512, 1024])
        # Diagnose both sides with one stable binary64 sigmoid. Preserve
        # actual choices even if an FP32 tie would sort differently.
        def scores(values, selected):
            values = values.astype(np.float64)
            e = np.exp(-abs(values))
            ranks = np.where(values < 0, e, 1.)/(1.+e)+bias
            outside = np.ones(512, dtype=bool)
            outside[selected] = False
            margin = float(ranks[selected].min()-ranks[outside].max())
            return dict(margin=margin, scores=ranks.tolist(), ids=selected.tolist())

        matched = {int(i): float(w) for i, w in zip(other, weights, strict=True)}
        errors = [abs(float(w)-matched[i]) for i, w in zip(native['ids'], native['weights'],
                                                           strict=True) if i in matched]
        record.update(logit_error=float(abs(native['gate']-logits).max()),
                      shared=len(errors), weight_error=max(errors, default=None),
                      native=scores(native['gate'], native['ids']),
                      reference=scores(logits, other),
                      weights=[native['weights'].tolist(), weights.tolist()])


def report(native_path, folder, detail=False, *, turns=False):
    positions = len(TURN_TOKENS) if turns else 5
    data, digest = capture(native_path, positions=positions)
    routes = list(route_deltas(folder/'routes.i32', data, positions=positions))
    if detail:
        router_details(folder, data, routes, positions=positions)
    blocks = list(block_deltas(folder/'blocks.f32', native_path, positions=positions))
    predictions = []
    for pos, ref in enumerate(rows(folder/'logits.f32', raw=True, positions=positions)):
        native = data[pos, 'final']['logits'].astype(np.float64)
        decision = describe(native, ref)
        decision['top'] = [[int(i), float(ref[i])] for i in np.argsort(-ref, kind='stable')[:10]]
        predictions.append(decision)
    return dict(native=digest, routes=routes, blocks=blocks, predictions=predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--router-detail', action='store_true', help='require router.f32')
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    args = parser.parse_args()
    result = report(args.native, args.folder, args.router_detail, turns=args.turns)
    print(json.dumps(result, allow_nan=False))
    if (any(r['slots'] for r in result['routes']) or
            (args.router_detail and any(r['logit_error'] or r['weight_error']
                                        for r in result['routes'])) or
            any(b['changes'] for b in result['blocks']) or
            any(d['max_abs'] for d in result['predictions'])):
        raise SystemExit('NeMo-method and native captures differ')
