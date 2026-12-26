# SPDX-License-Identifier: Apache-2.0
"""S-V14. Verify native results against the S-V13 forecast and isolate unseen charts."""
import json
from pathlib import Path
import sys

import displacement
import hot_report
import http_four
import http_holdout
import vision_screen
import zero_report
from cap_report import verify_workers
from http_hot import RUNS, require, schedule

FORECAST = '6cd32b1b1a549963cd604fb22e66c283103160ce00d62568bc775abd4d528f71'
POLICIES = ('default', 'four-uses', 'default')


def verify_inputs(current, original):
    extra = {f'chart{i}' for i in range(6, 12)}
    require(set(current) - original.keys() == extra and
            all(current.get(k) == v for k, v in original.items()), 'fixture drift')
    require(len({current[f'chart{i}'][1] for i in range(12)}) == 12, 'duplicate chart')


def images(runs):
    # Keep one-off observations separate from repeated trials.
    result = {}
    for batch in zip(*runs, strict=True):
        row = batch[0]
        if row['arm'] == 'unseen' and row['key'].startswith('chart'):
            result[row['key']] = {
                name: dict(prefill_ms=r['prefill']['ns']/1e6, decode_ms=r['decode']['ns']/1e6,
                           uploads=r['decode']['uploads'], bytes=r['decode']['bytes'])
                for name, r in zip(RUNS, batch)}
    require(set(result) == {f'chart{i}' for i in range(6, 12)}, 'unseen chart set')
    return result


def report(root, baseline, screen, study=http_four, extra_arms=()):
    original, path = baseline/'final.json', screen/'final.json'
    require(displacement.digest(original) == zero_report.FORECAST and
            displacement.digest(path) == FORECAST, 'replay report drift')
    sources = json.loads(original.read_text())['workloads']
    forecasts = json.loads(path.read_text())
    result = {}
    for key in ('charts', 'short'):
        directory = root/key
        capture = baseline/key/'capture'
        if key == 'charts':
            verify_inputs(json.loads((directory/'control1/inputs.json').read_text()),
                          json.loads((capture/'inputs.json').read_text()))
            evidence = http_holdout.report(directory, schedule=study.sequence)
            order = study.plan(directory/'control1')
            evidence['focus'] = zero_report.focus(directory, order, ('focus1', 'focus3', 'unseen', *extra_arms))
            evidence['images'] = hot_report.load(directory, images)
        else:
            evidence = dict(timing=hot_report.load(directory))
            order = list(schedule())
        evidence['providers'] = verify_workers(directory, RUNS, POLICIES, len(order))
        forecast = dict(log=sources[key]['log'], records=forecasts[key]['records'])
        evidence['validation'] = zero_report.verify_replay(
            directory, capture, forecast, order, POLICIES, vision_screen.Screen)
        result[key] = evidence
    require(result['charts']['providers'] == result['short']['providers'], 'binary drift')
    return result


if __name__ == '__main__':
    _, root, baseline, screen = sys.argv
    result = report(Path(root), Path(baseline), Path(screen))
    print(json.dumps(result, indent=2))
    require(not any(result['charts']['failures'].values()), 'quality failure')
