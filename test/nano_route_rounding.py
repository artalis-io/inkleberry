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


def order_crossings(a, b):
    """Cross selected weight normalization order with product addition order."""
    np.testing.assert_array_equal(a['gate'], b['gate'])
    np.testing.assert_array_equal(np.sort(a['ids']), np.sort(b['ids']))
    if len(set(a['ids'])) != 10:
        raise ValueError('expected distinct routes')
    outputs = np.empty((2, 2, 768))
    for j, donor in enumerate((a, b)):
        expected = normalize(donor['gate'][donor['ids']])[0]
        np.testing.assert_array_equal(expected, donor['weights'])
        by_id = {int(key): i for i, key in enumerate(donor['ids'])}
        for i, recipient in enumerate((a, b)):
            index = [by_id[int(key)] for key in recipient['ids']]
            values = recipient['individual'].reshape(10, 768)
            np.testing.assert_array_equal(values, donor['individual'].reshape(10, 768)[index])
            terms = values*expected[index, None]
            outputs[i, j] = bf(np.cumsum(terms, axis=0, dtype=np.float32)[-1])
        np.testing.assert_array_equal(outputs[j, j], donor['sum'])
    return outputs


def verified_original(row, base, index, corrected):
    # Require exactly the prescribed change before checking the underlying dot.
    for field in base:
        expected = base[field]
        if field in ('norm', 'up', 'streams'):
            continue
        if field == 'sum':
            expected = expected.copy()
            expected[index] = corrected
        np.testing.assert_array_equal(row[field], expected)
    return dict(row, sum=base['sum'])


def report_orders(left, right, source=None):
    a, ha = capture(left)
    b, hb = capture(right)
    print(ha, hb)
    if source:
        from nano_sum_intervention import first_sum
        base, digest = capture(source)
        target, index, corrected = first_sum(base)
        print('intervention', digest, *target, index, corrected)
    # Once streams change, the next expert inputs are no longer controlled.
    for key, row in a.items():
        other = b[key]
        for field in row.keys() - {'ids', 'weights', 'individual', 'sum', 'norm', 'up', 'streams'}:
            np.testing.assert_array_equal(row[field], other[field])
        if 'ids' in row:
            if source and key == target:
                original = [verified_original(x, base[key], index, corrected) for x in (row, other)]
                order_crossings(*original)
                for field in ('norm', 'up', 'streams'):
                    np.testing.assert_array_equal(row[field], other[field])
                continue
            crossed = order_crossings(row, other)
            for i in np.flatnonzero(row['sum'] != other['sum']):
                print('sum', *key, int(i), crossed[:, :, i].tolist())
        if 'streams' in row:
            changed = np.flatnonzero(row['streams'] != other['streams'])
            if len(changed):
                print('streams', *key, len(changed), int(changed[0]))
                return
    print('no residual differences')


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--stages', action='store_true')
    modes.add_argument('--orders', action='store_true',
                       help='instead compare two five-position fixed-membership captures')
    parser.add_argument('--sum-base', type=Path, help='verify the shared single-sum intervention')
    args = parser.parse_args()
    if args.sum_base and not args.orders:
        parser.error('--sum-base requires --orders')
    if args.carry.samefile(args.weight):
        parser.error('expected separate traces')
    if args.orders:
        report_orders(args.carry, args.weight, args.sum_base)
    else:
        report(args.carry, 0, args.stages)
        report(args.weight, 1, args.stages)
