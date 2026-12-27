# SPDX-License-Identifier: Apache-2.0
"""Aggregate private connected comparison logs without exposing tensor data."""
import argparse
import json
import math
from pathlib import Path

from nano_compare_device import PATTERN, fields


def summarize(results):
    totals = {}
    for key, row in results.items():
        parts = key.split('.')
        field = parts[-1]
        if field == 'logits' and len(parts) == 3 and parts[1] != 'final':
            field = 'gate'
        count, misses = row['count'], row['misses']
        if (type(count) is not int or type(misses) is not int or
                not 0 <= misses <= count or not count):
            raise ValueError(key)
        total = totals.setdefault(field, dict(count=0, misses=0, mean_abs=0.,
                                              max_abs=0., max_rel=0.))
        for name in ('max_abs', 'mean_abs', 'max_rel'):
            if not math.isfinite(row[name]) or row[name] < 0:
                raise ValueError(key)
        total['count'] += count
        total['misses'] += misses
        total['mean_abs'] += row['mean_abs'] * count
        for name in ('max_abs', 'max_rel'):
            total[name] = max(total[name], row[name])
    for total in totals.values():
        total['mean_abs'] /= total['count']
    return totals


def report(path, positions):
    with path.open() as stream:
        records = [json.loads(line) for line in stream if line.startswith('{')]
    if len(records) != 1:
        raise ValueError('expected one complete comparison')
    results = records[0]
    expected = {}
    connected = '0.logits' in results
    for pos in range(positions):
        for layer, field, size in fields(PATTERN, pos):
            if connected:
                field = {'gate': 'logits', 'projected': 'projection'}.get(field, field)
            key = (f'{pos}.logits' if connected and layer == 'final'
                   else f'{pos}.{layer}.{field}')
            expected[key] = size
        expected[f'{pos}.top'] = 10
    if {k: v['count'] for k, v in results.items()} != expected:
        raise ValueError('incomplete or incompatible connected trace')
    rows = summarize(results)
    count = sum(r['count'] for r in rows.values())
    misses = sum(r['misses'] for r in rows.values())
    print(json.dumps(dict(count=count, misses=misses, fields=rows), sort_keys=True, indent=2))
    return bool(misses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path)
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    extent.add_argument('--five', action='store_true')
    args = parser.parse_args()
    raise SystemExit(report(args.log, 26 if args.turns else 5 if args.five else 2))
