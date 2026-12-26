# SPDX-License-Identifier: Apache-2.0
"""S-V12 timing and per-forward checks against the frozen S-V11 replay."""
import json
from pathlib import Path
import sys

import displacement
import hot_report
import http_holdout
import http_zero
import vision_replay
from cap_report import verify_workers
from http_hot import RUNS, require, schedule

POLICIES = ('default', 'absent-cap-0', 'default')
FORECAST = '0e6db2bfa1599758dafdf54efae381c114e27302d0aee0b5de44d640b8d1b977'


def verify_traffic(row, forecast, policy):
    require((row['arm'], row['key'], row['m']) ==
            (forecast['arm'], forecast['key'], forecast['calls']), 'forecast order')
    traffic = [row[phase][field] for phase in ('prefill', 'decode') for field in ('uploads', 'bytes')]
    require(traffic == forecast['totals'][policy], 'forecast traffic mismatch')


def verify_replay(root, capture, forecast, order, policies=POLICIES, factory=vision_replay.Cache):
    log = capture/'server.log'
    require(displacement.digest(log) == forecast['log'], 'capture hash')
    caches = {p: factory(p) for p in set(policies)}
    calls = compared = 0
    with log.open() as stream:
        picks = (line for line in stream if line.startswith('sv11 '))
        vision_replay.prime(picks, caches)
        prior = displacement.groups(capture)
        runs = [displacement.groups(root/name) for name in RUNS]
        for i, batch in enumerate(zip(*runs, order, strict=True)):
            *groups, expected = batch
            require(all((r['arm'], r['key'], r['m']) == expected for r, _, _ in groups),
                    'worker schedule')
            original = i < len(forecast['records'])
            if original:
                ref, steps, _ = next(prior)
                for (row, _, _), policy in zip(groups, policies, strict=True):
                    verify_traffic(row, forecast['records'][i], policy)
                    require(row['signature'] == ref['signature'], 'capture output drift')
            for j, (a, b, c) in enumerate(zip(*(g for _, g, _ in groups), strict=True)):
                calls += 1
                require(a[:3] == c[:3] and a[4:] == c[4:], 'control residency drift')
                require((a[0], a[2], a[-1]) == (b[0], b[2], b[-1]), 'routing or token drift')
                if original:
                    layers = vision_replay.routes(picks, a[2])
                    require(a[:3] == steps[j][:3] and a[4:] == steps[j][4:], 'capture drift')
                    for policy, event in zip(policies[:2], (a, b)):
                        require(caches[policy].forward(layers, a[2]) == (event[1], *event[4:6]),
                                f'{policy} replay mismatch at {i}/{j}')
                    compared += 1
        require(next(prior, None) is None and next(picks, None) is None, 'incomplete replay')
    return dict(calls=calls, replayed=compared)


def focus(root, order, arms=('focus1', 'focus3')):
    start = len(list(http_holdout.sequence()))
    return hot_report.load(root, lambda runs: hot_report.compare(
        [rows[start:] for rows in runs], arms, order[start:], warmups=0))


def report(root, baseline):
    path = baseline/'final.json'
    require(displacement.digest(path) == FORECAST, 'S-V11 report drift')
    forecasts = json.loads(path.read_text())['workloads']
    result = {}
    for key in ('charts', 'short'):
        directory = root/key
        capture = baseline/key/'capture'
        if key == 'charts':
            require((directory/'control1/inputs.json').read_bytes() ==
                    (capture/'inputs.json').read_bytes(), 'input drift')
            evidence = http_holdout.report(directory, schedule=http_zero.sequence)
            require(not any(evidence['failures'].values()), 'quality failure')
            order = http_zero.plan(directory/'control1')
            evidence['focus'] = focus(directory, order)
        else:
            evidence = dict(timing=hot_report.load(directory))
            order = list(schedule())
        evidence['providers'] = verify_workers(directory, RUNS, POLICIES, len(order))
        evidence['validation'] = verify_replay(directory, capture, forecasts[key], order)
        result[key] = evidence
    require(result['charts']['providers'] == result['short']['providers'], 'binary drift')
    return result


if __name__ == '__main__':
    _, root, baseline = sys.argv
    print(json.dumps(report(Path(root), Path(baseline)), indent=2))
