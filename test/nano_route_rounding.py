# SPDX-License-Identifier: Apache-2.0
"""Isolate expert normalization on each trace's own ordered selections."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from nano_ordered import device_profile
from nano_profile_delta import capture
from nano_real import TURN_TOKENS, bf
from nano_state_rounding import dec, nearest, nearest_bf16


def normalize(logits):
    if logits.shape != (10,) or not np.isfinite(logits).all():
        raise ValueError('invalid selected logits')
    ordered = device_profile().logistic(logits)
    z = logits.astype(np.float64)
    e = np.exp(-abs(z))
    precise = np.where(z < 0, e, 1.)/(1.+e)
    gain = np.float32(3.16)
    if ordered.sum() <= 0 or precise.sum() <= 0:
        raise ValueError('empty route')
    return (gain*(ordered/np.cumsum(ordered, dtype=np.float32)[-1]),
            (float(gain)*(precise/np.cumsum(precise)[-1])).astype(np.float32),
            3.16*precise/precise.sum())


def reference(logits, values, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        scores = [1/(1+(-dec(x)).exp()) for x in logits]
        total = sum(s*dec(x) for s, x in zip(scores, values, strict=True))
        return nearest_bf16(Decimal('3.16')*total/sum(scores))


def reductions(weights, values):
    """Round once after an exact dot, after FP32 products or after serial FP32 adds."""
    if weights.shape != (10,) or values.shape != (10,):
        raise ValueError('expected ten selected experts')
    with localcontext() as ctx:
        # Even sums spanning FP32 products from 2**-298 to 2**256 fit.
        ctx.prec = 400
        terms = [dec(w)*dec(x) for w, x in zip(weights, values, strict=True)]
        products = [dec(nearest(x)) for x in terms]
        total = Decimal(0)
        for x in products:
            total = dec(nearest(total+x))
        return tuple(nearest_bf16(x) for x in (sum(terms), sum(products), total))


def stages(row, changed):
    logits = row['gate'][row['ids']]
    weights = normalize(logits)[:2]
    values = row['individual'].reshape(10, 768)
    for index in changed:
        x = values[:, index]
        ideal = reference(logits, x, 140)
        results = [reductions(w, x) for w in weights]
        for w, result in zip(weights, results, strict=True):
            if result[-1] != bf(np.cumsum(x*w, dtype=np.float32)[-1]):
                raise ValueError('serial FP32 reconstruction failed')
        # Both, neither or just one of the methods may match at each stage.
        matches = [''.join(str(int(v == ideal)) for v in column)
                   for column in zip(*results, strict=True)]
        yield int(index), matches


def analyze(row, control):
    logits = row['gate'][row['ids']]
    weights = normalize(logits)
    np.testing.assert_array_equal(weights[control], row['weights'])
    values = row['individual'].reshape(10, 768)
    outputs = [bf(np.cumsum(values*w[:, None], axis=0, dtype=np.float32)[-1]) for w in weights[:2]]
    np.testing.assert_array_equal(outputs[control], row['sum'])
    changed = np.flatnonzero(outputs[0] != outputs[1])
    votes = [0, 0, 0]
    for index in changed:
        x = values[:, index]
        expected = reference(logits, x, 80)
        if expected != reference(logits, x, 140):
            raise ValueError('unstable decimal reference')
        votes[0 if expected == outputs[0][index] else 1 if expected == outputs[1][index] else 2] += 1
    errors = abs(weights[control].astype(np.float64)-weights[2])
    return errors, votes, changed


def report(path, control, detail=False):
    patterns = Counter()
    data, digest = capture(path, positions=len(TURN_TOKENS))
    print(digest)
    errors, counts = [], []
    for key, row in data.items():
        if 'ids' not in row:
            continue
        error, votes, changed = analyze(row, control)
        if len(changed):
            print(*key, int(changed[0]), *votes)
            if detail:
                for index, matches in stages(row, changed):
                    print('stages', *key, index, *matches)
                    patterns[tuple(matches)] += 1
        errors.append(error)
        counts.append(votes)
    for pattern, count in sorted(patterns.items()):
        print('pattern', *pattern, count)
    errors = np.stack(errors)
    print('weights', errors.size, int((errors > 2e-7).sum()), float(errors.max()),
          float(errors.mean()), 'aggregate votes', *np.sum(counts, axis=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('carry', type=Path)
    parser.add_argument('weight', type=Path)
    parser.add_argument('--stages', action='store_true')
    args = parser.parse_args()
    if args.carry.samefile(args.weight):
        parser.error('expected separate traces')
    report(args.carry, 0, args.stages)
    report(args.weight, 1, args.stages)
