# SPDX-License-Identifier: Apache-2.0
"""S-V16. Compare two passes through the same requests on three fresh workers."""
import json
from pathlib import Path
from statistics import median
import sys

import displacement
import hot_report
import http_stability as study
from cap_report import verify_workers
from four_report import POLICIES
from http_hot import RUNS, require

BASELINE = 'c737c0d7e45d3c14f0a32275622b1bac150396139ea4ac494e420fefef0e985f'
ROLES = (*study.TASKS, 'primer', 'chart5', 'repeat', 'half', 'full', 'window', 'essay0')


def change(before, after):
    require(all(x > 0 for x in before+after), 'invalid duration')
    return hot_report.distribution([100*(y/x-1) for x, y in zip(before, after, strict=True)])


def compare(values):
    require(all(len(row) == 12 for row in values), 'incomplete passes')
    medians = {k: hot_report.distribution(row) for k, row in zip(RUNS, values, strict=True)}
    drift = {k: change(row[:6], row[6:]) for k, row in zip(RUNS, values)}
    controls = {RUNS[i]: change(values[i], values[1]) for i in (0, 2)}
    return dict(ms=medians, delta_pct=controls, second_pass_pct=drift)


def timings(runs):
    by_role = {}
    for i, role in enumerate(ROLES):
        trials = [rows[2+i::len(ROLES)] for rows in runs]
        by_role[role] = {phase: compare([[r[phase]['ns']/1e6 for r in rows] for rows in trials])
                         for phase in ('prefill', 'decode')}
    for name, start, length in [('chart_pair', 4, 2), ('window_pair', 8, 2), ('cycle', 0, 10)]:
        by_role[name] = compare([[sum(r[p]['ns'] for r in rows[i:i+length]
                                      for p in ('prefill', 'decode'))/1e6
                                  for i in range(2+start, len(rows), len(ROLES))] for rows in runs])
    return by_role


def resources(path):
    samples = [json.loads(line) for line in (path/'resources.jsonl').read_text().splitlines()]
    require(len(samples) >= 30 and not any(r['VmSwap'] for r in samples), 'resource evidence')
    # Compare steady-state samples, excluding startup and shutdown.
    n = len(samples)
    early, late = samples[n//4:n//3], samples[2*n//3:3*n//4]
    def memory(read):
        return [median(map(read, early)), median(map(read, late)), max(map(read, samples))]
    return dict(seconds=samples[-1]['time']-samples[0]['time'], samples=n,
                rss_kib=memory(lambda r: r['VmRSS']), locked_kib=memory(lambda r: r['VmLck']),
                gpu_mib={gpu: memory(lambda r: r['gpu'][gpu][0]) for gpu in samples[0]['gpu']})


def check_steps(root):
    calls = 0
    groups = [displacement.groups(root/name) for name in RUNS]
    for batch in zip(*groups, strict=True):
        for a, b, c in zip(*(steps for _, steps, _ in batch), strict=True):
            require(a[:3] == c[:3] and a[4:] == c[4:], 'control residency drift')
            require((a[0], a[2], a[-1]) == (b[0], b[2], b[-1]), 'expert or token drift')
            calls += 1
    return calls


def report(root, previous):
    path = previous/'report.json'
    require(displacement.digest(path) == BASELINE, 'S-V15 report drift')
    plans = [study.plan(root/name) for name in RUNS]
    require(plans[0] == plans[1] == plans[2], 'response length drift')
    providers = verify_workers(root, RUNS, POLICIES, len(plans[0]))
    require(providers == json.loads(path.read_text())['charts']['providers'], 'binary drift')
    original = previous/'charts/control1'
    known = json.loads((original/'inputs.json').read_text())
    refs = {r['key']: r['signature'] for r in json.loads((original/'samples.json').read_text())}
    manifest = json.loads((root/'control1/inputs.json').read_text())
    require(set(manifest) == {key for _, key, _ in plans[0]}, 'input set')
    for key, value in manifest.items():
        if key.startswith('visual_'):
            require(value[0] == 1024 and len(bytes.fromhex(value[1])) == 32, 'visual fixture')
        else:
            require(value == known[key], 'S-V15 input drift')
    require(len({v[1] for v in manifest.values()}) == len(manifest), 'duplicate fixture')
    failures = {}
    for name in RUNS:
        worker = root/name
        require(json.loads((worker/'inputs.json').read_text()) == manifest, 'worker input drift')
        answers = json.loads((worker/'answers.json').read_text())
        failures[name] = [row['key'] for row in answers if not row['passed']]
        for row, expected in zip(json.loads((worker/'samples.json').read_text()), plans[0], strict=True):
            key = row['key']
            require((row['arm'], key, row['m']) == expected and row['n'] == manifest[key][0],
                    'request drift')
            require(refs.setdefault(key, row['signature']) == row['signature'], 'output drift')
            if key == 'window':
                require(row['m'] == 512, 'short window')
    return dict(providers=providers, failures=failures, timing=hot_report.load(root, timings),
                calls=check_steps(root), resources={name: resources(root/name) for name in RUNS})


if __name__ == '__main__':
    _, root, previous = sys.argv
    evidence = report(Path(root), Path(previous))
    print(json.dumps(evidence, indent=2))
    require(not any(evidence['failures'].values()), 'quality failure')
