#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Summarize six bounded Nsight SQLite exports and separate routing diagnostics.
Usage: python3 tools/analyze_batch2_profile.py EVIDENCE_DIRECTORY
Kernel span shares include PDL overlap; they are not exclusive wall-time fractions.
"""
import collections
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def union_ns(intervals):
    end, total = 0, 0
    for start, finish in sorted(intervals):
        require(type(start) is int and type(finish) is int and 0 <= start < finish, "invalid interval")
        total += max(0, finish - max(end, start))
        end = max(end, finish)
    return total


def family(name):
    for key, label in [('moe_up', 'MoE up'), ('moe_down', 'MoE down'),
                       ('mega_controller', 'Controllers'), ('qkvrg_fused', 'QKV/RG dense'),
                       ('linear_nvfp4', 'Other dense'), ('lm_head', 'LM head'),
                       ('tail_attn', 'Attention'), ('attn_merge', 'Attention'),
                       ('sconv_prep_store', 'KV/sconv'), ('mega_mlp_post', 'Stateful post/norm'),
                       ('mega_attn_post', 'Stateful post/norm')]:
        if key in name:
            return label
    return 'Other'


def trace(path):
    require(path.is_file(), f'missing trace {path.name}')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k '
                          'join StringIds s on s.id=k.demangledName order by k.start').fetchall()
        require(bool(rows), 'empty kernel capture')
        api = db.execute('select count(*),sum(end-start) from CUPTI_ACTIVITY_KIND_RUNTIME').fetchone()
    groups = collections.Counter()
    names = collections.Counter()
    for start, end, name in rows:
        groups[family(name)] += end - start
        names[name] += end - start
    summed = sum(groups.values())
    union = union_ns([(a, b) for a, b, _ in rows])
    span = max(b for _, b, _ in rows) - min(a for a, _, _ in rows)
    return {'capture': path.name, 'kernels': len(rows), 'sum_kernel_ns': summed,
            'kernel_union_ns': union, 'kernel_window_ns': span,
            'overlap_ns': summed - union,
            'family_share_percent': {k: v * 100 / summed for k, v in groups.most_common()},
            'top_kernels': [{'name': k, 'ns': v} for k, v in names.most_common(12)],
            'runtime_api_calls': api[0], 'sum_runtime_api_ns': api[1]}


def routing(records):
    panels, current = [], None
    for row in records:
        if row.get('kind') == 'workload':
            require(row.get('pair') == len(panels), 'wrong routing workload order')
            current = {'workload': row, 'rows': [], 'pairs': 0}
            panels.append(current)
        elif row.get('kind') == 'routing_overlap':
            require(current is not None, 'routing before workload')
            require(row.get('step') == len(current['rows']), 'missing/repeated routing step')
            h = row.get('histogram', [])
            require(len(h) == 9 and all(type(n) is int and n >= 0 for n in h) and sum(h) == 48,
                    'invalid expert histogram')
            shared = sum(i * n for i, n in enumerate(h))
            require(row.get('visits') == 48 and row.get('shared_experts') == shared and
                    row.get('expert_union') == 768 - shared, 'expert accounting mismatch')
            current['rows'].append(row)
        elif row.get('kind') == 'pair':
            require(current is not None and row.get('pass') is True, 'failed routing token check')
            current['pairs'] += 1
        else:
            raise ValueError('unexpected routing record')
    require(len(panels) == 3 and all(len(p['rows']) == 8 and p['pairs'] == 2 for p in panels), 'incomplete routing capture')
    summaries = []
    for p in panels:
        hist = [sum(row['histogram'][i] for row in p['rows']) for i in range(9)]
        shared = sum(i * n for i, n in enumerate(hist))
        visits = sum(hist)
        summaries.append({'workload': p['workload'], 'paired_visits': visits,
                          'intersection_histogram': hist,
                          'mean_shared_experts': shared / visits,
                          'selection_redundancy_percent': 100 * shared / (16 * visits)})
    return summaries


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    try:
        root = Path(sys.argv[1])
        commands = json.loads((root / 'commands.json').read_text())
        require([r['mode'] for r in commands] == ['serial', 'grouped'] and
                all(type(r['exit_code']) is int and r['exit_code'] == 0 for r in commands), 'failed profiling process')
        route_report = json.loads((root / 'routing-command.json').read_text())
        require(type(route_report['exit_code']) is int and route_report['exit_code'] == 0, 'failed routing process')
        for mode in ['serial', 'grouped']:
            pairs = []
            workloads = []
            for line in (root / f'{mode}.stdout').read_text().splitlines():
                if not line.startswith('{'):
                    continue
                row = json.loads(line)
                if row.get('kind') == 'pair':
                    pairs.append(row)
                elif row.get('kind') == 'workload':
                    workloads.append(row)
            require(len(pairs) == 6 and all(r.get('pass') is True for r in pairs) and
                    len(workloads) == 3, 'missing/failed profiled token comparisons')
        captures = [trace(root / f'{mode}.{i}.sqlite') for mode in ['serial', 'grouped'] for i in range(1, 4)]
        records = [json.loads(line) for line in (root / 'routing.stdout').read_text().splitlines() if line.startswith('{')]
        print(json.dumps({'format_version': 1, 'passed': True, 'captures': captures,
                          'routing': routing(records),
                          'timing_scope': 'Eight instrumented iterations; kernel shares overlap under PDL. Not throughput qualification.'}, indent=2))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        raise SystemExit(f'invalid B2 profile: {exc}') from exc


if __name__ == '__main__':
    main()
