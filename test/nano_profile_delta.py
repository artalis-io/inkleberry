# SPDX-License-Identifier: Apache-2.0
"""Offline paired traces. Redirect full reports to private storage."""
import argparse
import contextlib
import sys
import hashlib
import json
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN, fields
from nano_connected import ordered, reader, sigmoid
from nano_logits import describe
from nano_real import LITERAL_TOKENS, TURN_TOKENS
from nano_ordered import device_profile


def capture(path, *, positions=5):
    data = np.memmap(path, dtype='=f4', mode='r')
    result = {}
    offset = 0
    for pos in range(positions):
        for layer, name, size in fields(PATTERN, pos):
            v = data[offset:offset+size]
            offset += size
            if len(v) != size:
                raise ValueError('truncated trace')
            if name in ('ids', 'selected'):
                v = v.view('=u4')
                if len(set(v)) != size or max(v) >= (512 if name == 'ids' else pos+1):
                    raise ValueError('invalid selection')
            elif not np.isfinite(v).all():
                raise ValueError('nonfinite trace')
            result.setdefault((pos, layer), {})[name] = v
    if offset != data.size:
        raise ValueError('unexpected suffix')
    return result, hashlib.sha256(data).hexdigest()


def delta(a, b):
    changes = np.flatnonzero(a != b)
    if not len(changes):
        return None
    i = int(changes[0])
    diff = abs(a.astype(np.float64)-b)
    return dict(count=len(changes), first=i, pair=[a[i].item(), b[i].item()],
                maximum=float(diff.max()), mean=float(diff.mean()))


def vector_gate(gate, shortcut):
    """Replay the BF16 octet dot using complete 32-lane tiles."""
    if (gate.ndim != 2 or not gate.size or gate.shape[1] % 256
            or shortcut.shape != (gate.shape[1],)):
        raise ValueError('incomplete router tiles')
    for operand in (gate, shortcut):
        f = operand.astype(np.float32)
        if (not np.isfinite(operand).all() or not np.array_equal(f, operand)
                or np.any(f.view(np.uint32) & 65535)):
            raise ValueError('expected BF16 router operands')
    # Separate multiply and add reproduce FMA only for exact products.
    products = gate.astype(np.float64, copy=False)*shortcut
    terms = products.astype(np.float32)
    if not np.array_equal(terms, products):
        raise ValueError('inexact router products')
    # Visit each lane's octets in increasing tile order. Fold high halves
    # onto low halves to recover the result published by lane zero.
    tiles = terms.reshape(len(gate), -1, 32, 8)
    lanes = np.zeros((len(gate), 32), dtype=np.float32)
    for tile in tiles.transpose(1, 3, 0, 2):
        for column in tile:
            lanes += column
    while lanes.shape[1] > 1:
        lower, upper = np.split(lanes, 2, axis=1)
        lanes = lower+upper
    if not np.isfinite(lanes).all():
        raise ValueError('nonfinite router projection')
    return lanes[:, 0]


def route(block, gate, bias, *, vector=False, cross=False):
    logits = block['gate']
    shortcut = block['shortcut'].astype(np.float64)
    projection = vector_gate if vector else ordered
    if not np.array_equal(projection(gate, shortcut), logits):
        raise ValueError('router projection mismatch')
    scores = device_profile().logistic(logits)
    ranks = scores+bias.astype(np.float32)
    order = np.argsort(-ranks, kind='stable')
    ids = order[:10]
    if not np.array_equal(ids, block['ids']):
        raise ValueError('router selection mismatch')
    total = np.cumsum(scores[ids], dtype=np.float32)[-1]
    weights = np.float32(3.16)*(scores[ids]/total)
    if not np.array_equal(weights, block['weights']):
        raise ValueError('router weights mismatch')
    # Hold the shortcut fixed. Vary only the projection and score arithmetic.
    alt = sigmoid(gate @ shortcut)+bias
    ordered64 = np.argsort(-alt, kind='stable')[:10]
    result = dict(ids=ids.tolist(), margin=float(ranks[ids[-1]]-ranks[order[10]]),
                  runner=int(order[10]), logits=logits.tolist(), sigmoid=scores.tolist(),
                  ranks=ranks.tolist(), weights=weights.tolist(), ids64=ordered64.tolist())
    if cross:
        other = ordered if vector else vector_gate
        replay = other(gate, shortcut).astype(np.float32)
        crossed = device_profile().logistic(replay)+bias.astype(np.float32)
        picks = np.argsort(-crossed, kind='stable')[:11]
        result['cross'] = dict(ids=picks[:10].tolist(), runner=int(picks[10]),
                               margin=float(crossed[picks[9]]-crossed[picks[10]]),
                               max_logit_delta=float(abs(replay-logits).max()))
    return result


def compare(left, right, read=None, *, turns=False, literal=False, vector_router=False):
    if vector_router and read is None:
        raise ValueError('vector router replay requires checkpoint weights')
    if turns and literal:
        raise ValueError('conflicting trace fixtures')
    tokens = [1, 42, 17, 42, 2047]
    if turns or literal:
        tokens = list(TURN_TOKENS if turns else LITERAL_TOKENS)
    a, ha = capture(left, positions=len(tokens))
    b, hb = capture(right, positions=len(tokens))
    report = dict(sha256=[ha, hb], inputs=tokens, layers=[], predictions=[])
    for (pos, layer), x in a.items():
        y = b[pos, layer]
        changes = {name: d for name in x if (d := delta(x[name], y[name]))}
        if layer == 'final':
            z = [v['logits'].astype(np.float64) for v in (x, y)]
            result = describe(*z)
            result['top'] = [[[int(i), float(v[i])] for i in np.argsort(-v, kind='stable')[:10]]
                             for v in z]
            report['predictions'].append(result)
            continue
        row = dict(pos=pos, layer=layer, changes=changes)
        if 'ids' in x:
            ids, other = (set(v['ids'].tolist()) for v in (x, y))
            row.update(lost=sorted(ids-other), gained=sorted(other-ids))
            if read is not None:
                prefix = f'layers.{layer}.'
                gate, bias = read(prefix+'gate.weight'), read(prefix+'router_biases')
                routes = [route(x, gate, bias, cross=vector_router),
                          route(y, gate, bias, vector=vector_router, cross=vector_router)]
                if vector_router:
                    row['fixed_input'] = [dict(
                        membership=set(r['ids']) != set(r['cross']['ids']),
                        order=r['ids'] != r['cross']['ids'], **r['cross']) for r in routes]
                if ids != other:
                    row['routes'] = routes
                    row['bias'] = bias.tolist()
                    row['rank_shift'] = float(np.max(abs(np.subtract(*[r['ranks'] for r in routes]))))
                row['fp64_membership_changes'] = [
                    len(set(r['ids'])-set(r['ids64'])) for r in routes]
        report['layers'].append(row)
    return report


def decisions(report):
    """Report changed groups separately from changed decision slots."""
    layers, predictions = report['layers'], report['predictions']
    if len(predictions) != len(report['inputs']) or not predictions:
        raise ValueError('incomplete prediction trace')
    first = next(((row['pos'], row['layer'], next(iter(row['changes'])))
                  for row in layers if row['changes']), None)
    summary = dict(first_block_difference=first,
                routed=sum('lost' in row for row in layers),
                membership=sum(bool(row.get('lost')) for row in layers),
                order_or_membership=sum('ids' in row['changes'] for row in layers),
                sparse_order=sum('selected' in row['changes'] for row in layers),
                greedy_changes=[i for i, row in enumerate(predictions)
                                if row['greedy'][0] != row['greedy'][1]],
                positions=len(predictions), peak_kl=max(row['kl'] for row in predictions),
                min_overlap=min(row['overlap'] for row in predictions))
    fixed = [row['fixed_input'] for row in layers if 'fixed_input' in row]
    if fixed:
        if len(fixed) != summary['routed']:
            raise ValueError('incomplete fixed-input replay')
        summary['fixed_input'] = [dict(
            membership=sum(pair[i]['membership'] for pair in fixed),
            order_or_membership=sum(pair[i]['order'] for pair in fixed),
            max_logit_delta=max(pair[i]['max_logit_delta'] for pair in fixed))
            for i in range(2)]
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--vector-router', action='store_true',
                        help='check ordered vs octet gates and swap reductions at fixed inputs')
    parser.add_argument('--summary', action='store_true', help='aggregate decisions only')
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument('--literal', action='store_true', help='five literal tokens without BOS')
    fixture.add_argument('--turns', action='store_true', help='26-position conversation')
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        read = reader(args.root) if args.root else None
    report = compare(args.left, args.right, read, turns=args.turns, literal=args.literal,
                     vector_router=args.vector_router)
    print(json.dumps(decisions(report) if args.summary else report, allow_nan=False))
