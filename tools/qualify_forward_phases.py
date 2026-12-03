#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Validate singleton C/candidate/C/candidate/C callback-timing evidence.
Usage: python3 tools/qualify_forward_phases.py EVIDENCE_DIRECTORY
The identical observer object is linked against released and candidate engines.
"""
import json
import math
from pathlib import Path
import statistics
import sys
from benchmark_serving import native_grade


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * p) - 1)]


def metrics(rows):
    intervals = []
    for r in rows:
        times = r.get('token_times_ns', [])
        require(len(times) == r['generated'] and all(type(t) is int for t in times), 'missing token timing')
        require(times[0] == r['first_token_ns'] and times[-1] <= r['elapsed_ns'], 'invalid token timeline')
        require(all(a < b for a, b in zip(times, times[1:])), 'nonmonotonic token timeline')
        intervals.extend(b - a for a, b in zip(times, times[1:]))
    decode_checked = rows[0]['generated'] >= 16
    require(not decode_checked or len(intervals) >= 50, 'insufficient ITL samples')
    ttft = [r['first_token_ns'] for r in rows]
    rates = [(r['generated'] - 1) * 1e9 / (r['elapsed_ns'] - r['first_token_ns']) for r in rows]
    return {'decode_checked': decode_checked, 'generated_tokens': rows[0]['generated'], 'ttft_median_ns': statistics.median(ttft), 'decode_median_tokens_s': statistics.median(rates),
            'ttft_cv': statistics.pstdev(ttft) / statistics.mean(ttft),
            'decode_cv': statistics.pstdev(rates) / statistics.mean(rates),
            'itl_p95_ns': percentile(intervals, .95), 'itl_p99_ns': percentile(intervals, .99),
            'itl_samples': len(intervals)}


def analyze(blocks):
    require(len(blocks) == 5, 'expected C/candidate/C/candidate/C')
    for block in blocks:
        native_grade(block, 'ar')
    result = []
    passed = True
    for case in range(7):
        selected = [[r for r in b if r['case'] == case] for b in blocks]
        reference = selected[0][0]
        for rows in selected:
            for row in rows:
                for field in ['input_sha256', 'config_sha256', 'prompt_tokens', 'tokens', 'generated', 'finish']:
                    require(row[field] == reference[field], 'singleton workload/output changed: ' + field)
                # Validate warmup timelines as well as measured observations.
                times = row.get('token_times_ns', [])
                require(len(times) == row['generated'] and bool(times), 'incomplete warmup/measurement timeline')
                require(all(type(t) is int for t in times) and times[0] == row['first_token_ns'] and
                        times[-1] <= row['elapsed_ns'] and all(a < b for a,b in zip(times,times[1:])),
                        'invalid warmup/measurement timeline')
        summaries = [metrics([r for r in rows if not r['warmup']]) for rows in selected]
        checks = []
        for i in [1, 3]:
            a, b, c = summaries[i - 1:i + 2]
            check = {'block': i, 'ttft_ratio': b['ttft_median_ns'] / min(a['ttft_median_ns'], c['ttft_median_ns']),
                     'decode_ratio': b['decode_median_tokens_s'] / max(a['decode_median_tokens_s'], c['decode_median_tokens_s']),
                     'itl_p95_ratio': b['itl_p95_ns'] / min(a['itl_p95_ns'], c['itl_p95_ns'])}
            check['decode_checked'] = b['decode_checked']
            check['passed'] = check['ttft_ratio'] <= 1.03 and (not b['decode_checked'] or
                             (check['decode_ratio'] >= .97 and check['itl_p95_ratio'] <= 1.05))
            passed &= check['passed']
            checks.append(check)
        result.append({'case': case, 'candidate_repetitions': 10, 'control_repetitions': 15,
                       'blocks': summaries, 'checks': checks})
    return {'format_version': 1, 'passed': passed,
            'scope': 'Singleton AR graph callback latency, identical observer, three controls and two candidate blocks',
            'cases': result}


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    try:
        root = Path(sys.argv[1])
        commands = json.loads((root / 'observer-commands.json').read_text())
        require([r['block'] for r in commands] == list(range(5)) and
                all(type(r['exit_code']) is int and r['exit_code'] == 0 and
                    r['candidate'] == bool(r['block'] % 2) for r in commands), 'failed/misordered observer runs')
        blocks = [[json.loads(line) for line in (root / f'observer-{i}.jsonl').read_text().splitlines()
                   if line.startswith('{')] for i in range(5)]
        report = analyze(blocks)
        print(json.dumps(report, indent=2))
        if not report['passed']:
            raise SystemExit('singleton performance gate failed; retain evidence and investigate')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f'invalid phase qualification: {exc}') from exc


if __name__ == '__main__':
    main()
