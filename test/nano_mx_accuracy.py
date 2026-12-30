# SPDX-License-Identifier: Apache-2.0
"""Exact decoded-product census on fixed W2 inputs. No acceptance threshold."""
import argparse
from decimal import Decimal, Inexact, localcontext
import json
from pathlib import Path

import numpy as np

from nano_connected import dynamic, reader
from nano_mx_reduction import grouped
from nano_profile_delta import capture, route
from nano_real import bf, fp8
from nano_state_rounding import dec, nearest_bf16


def exact_rows(weights, x):
    """Integer superaccumulator in units of 2**-149, including FP32 subnormals."""
    if (weights.ndim != 2 or not 0 < weights.shape[1] <= 12288 or not len(weights)
            or x.shape != (weights.shape[1],)):
        raise ValueError('invalid projection')
    # Two finite FP32 operands have an exact binary64 product. Require an
    # exact FP32 product too, before interpreting its exponent and significand.
    for a in (weights, x):
        if not np.isfinite(a).all() or not np.array_equal(a, a.astype(np.float32)):
            raise ValueError('expected finite FP32 operands')
    terms = weights.astype(np.float64)*x
    raw = terms.astype(np.float32)
    if not np.array_equal(raw, terms):
        raise ValueError('product outside exact FP32 domain')
    bits = raw.view(np.uint32)
    exponent = ((bits >> 23) & 255).astype(np.int32)
    mantissa = ((bits & 0x7fffff) | ((exponent != 0).astype(np.uint32) << 23)).astype(np.int64)
    mantissa[bits >> 31 != 0] *= -1
    # Even 12288 equal-sign terms in one bin sum to less than 2**38.
    bins = np.maximum(0, exponent-1) + 254*np.arange(len(weights))[:, None]
    totals = np.bincount(bins.ravel(), weights=mantissa.ravel(),
                         minlength=254*len(weights)).reshape(-1, 254)
    with localcontext() as ctx:
        ctx.prec = 400
        ctx.traps[Inexact] = True
        unit = Decimal(2)**-149
        for row in totals:
            n = sum(int(row[i]) << int(i) for i in np.flatnonzero(row))
            yield Decimal(n)*unit


def boundary(value):
    """Distance to the nearest BF16 midpoint in local FP32 ULPs."""
    n, d = value.copy_abs().as_integer_ratio()
    if not n:
        return 32768.
    e = n.bit_length()-d.bit_length()
    if n << max(-e, 0) < d << max(e, 0):
        e -= 1
    shift = max(e, -126)-7
    unit = d << max(shift, 0)
    offset = (n << max(-shift, 0)) % unit
    return abs(2*offset-unit)*32768/unit


def summarize(exact, raw):
    target = np.array([nearest_bf16(v) for v in exact])
    distance = np.array([boundary(v) for v in exact])
    stored = bf(raw)
    changed = stored[0] != stored[1]
    result = dict(rows=len(target), crossed=int(changed.sum()), ties=int((distance == 0).sum()),
                  near=int((distance <= 1).sum()), near_crossed=int((changed & (distance <= 1)).sum()),
                  both_miss=int(np.all(stored != target, axis=0).sum()))
    for label, y, z in zip(('ordered', 'vector'), raw, stored):
        err = abs(y-np.array(exact, dtype=np.float64))
        nonzero = target != 0
        result[label] = dict(misses=int((z != target).sum()), mean=float(err.mean()),
                             p95=float(np.percentile(err, 95)), maximum=float(err.max()),
                             stored_max=float(abs(z-target).max()),
                             stored_max_rel=float(abs((z[nonzero]-target[nonzero])/target[nonzero]).max(initial=0)))
    return result


def census(read, traces):
    for index in (0, 20, 39):
        layers = [layer for pos, layer in traces[0] if not pos and layer != 'final']
        layer = layers[index]
        sample = traces[0][0, layer]
        key = (f'layers.{layer}.shared_experts.' if 'latent' in sample else
               f'layers.{layer+1}.ffn.ffn.')+'w2.'
        for pos in range(5):
            for source, trace in enumerate(traces):
                block = trace[pos, layer]
                x = dynamic(block['activation'].astype(np.float64))
                exact, raw = [], np.empty((2, 3072))
                for start in range(0, 3072, 64):
                    rows = slice(start, start+64)
                    w, s = read(key+'weight', rows), read(key+'qscale_weight', rows)
                    values = fp8(w.reshape(-1, 32), s.reshape(-1, 1)).reshape(w.shape)
                    raw[:, rows] = grouped(values, s, x, x, 32, raw_output=True)
                    exact.extend(exact_rows(values, x))
                np.testing.assert_array_equal(bf(raw[source]), block['shared'])
                yield dict(layer=layer, pos=pos, source=('ordered', 'vector')[source],
                           **summarize(exact, raw))


def margins(read, traces):
    for key in traces[0]:
        if 'ids' not in traces[0][key]:
            continue
        prefix = f'layers.{key[1]}.'
        w, bias = read(prefix+'gate.weight'), read(prefix+'router_biases')
        a, b = [route(t[key], w, bias, vector=bool(i)) for i, t in enumerate(traces)]
        yield dict(key=key, changed=set(a['ids']) != set(b['ids']),
                   gaps=[r['margin'] for r in (a, b)],
                   fixed=[set(r['ids']) != set(r['ids64']) for r in (a, b)])


def check():
    w = np.array([[2.**90, 2.**-149, -2.**90], [1., 2.**-8, 0.],
                  [-1., -3*2.**-8, 0.], [1., 2.**-8, 2.**-23]])
    exact = list(exact_rows(w, np.ones(3)))
    assert exact[0] == dec(2.**-149)
    assert [boundary(v) for v in exact[1:]] == [0, 0, 1]
    assert [nearest_bf16(v) for v in exact[1:]] == [1, -1.015625, 1.0078125]
    for v in (np.nan, 2.**-150, 1+2.**-23):
        try:
            list(exact_rows(np.array([[v]]), np.array([1+2.**-23])))
        except ValueError:
            continue
        raise AssertionError('unsupported operand or product accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    check()
    if len(args.paths) == 3 and not args.check:
        root, left, right = args.paths
        traces = [capture(path)[0] for path in (left, right)]
        read = reader(root)
        for report in (census, margins):
            for result in report(read, traces):
                print(json.dumps(result, allow_nan=False), flush=True)
    elif args.paths or not args.check:
        parser.error('expected --check or ROOT ORDERED VECTOR')
