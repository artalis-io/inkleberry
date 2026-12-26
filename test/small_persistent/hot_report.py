# SPDX-License-Identifier: Apache-2.0
"""Validate a completed S-V7 bracket and summarize matched trials."""
import json
from pathlib import Path
from statistics import median
import sys

from http_hot import ARMS, RUNS, require, schedule


def summarize(rows, arms=ARMS, plan=None, warmups=2):
    by_arm = {arm: [] for arm in arms}
    plan = list(schedule()) if plan is None else plan
    require(len(rows) == len(plan) and (len(rows)-warmups) % 3 == 0, 'request count')
    for row, (arm, key, budget) in zip(rows, plan):
        require((row['arm'], row['key'], row['m']) == (arm, key, budget), 'schedule drift')
    for i in range(warmups, len(rows), 3):
        primer, prefix, follow = rows[i:i+3]
        metrics = {}
        for role, row in [('primer', primer), ('prefix', prefix), ('follow', follow)]:
            for phase in ('prefill', 'decode'):
                metrics[role+'_'+phase+'_ms'] = row[phase]['ns']/1e6
                metrics[role+'_'+phase+'_uploads'] = row[phase]['uploads']
            metrics[role+'_ms'] = metrics[role+'_prefill_ms'] + metrics[role+'_decode_ms']
            metrics[role+'_gib'] = (row['prefill']['bytes'] + row['decode']['bytes'])/2**30
        metrics['pair_ms'] = metrics['prefix_ms'] + metrics['follow_ms']
        metrics['all_ms'] = metrics['primer_ms'] + metrics['pair_ms']
        metrics['retained'] = follow['retained']
        by_arm[prefix['arm']].append(metrics)
    return by_arm


def distribution(values):
    return [median(values), min(values), max(values)]


def compare(runs, arms=ARMS, plan=None, names=RUNS, warmups=2):
    require(len(runs) == 3, 'missing control')
    signatures = [[(r['n'], r['signature']) for r in run] for run in runs]
    require(signatures[0] == signatures[1] == signatures[2], 'inconsistent outputs or routing')
    trials = [summarize(rows, arms, plan, warmups) for rows in runs]
    report = {}
    for arm in arms:
        report[arm] = {}
        for key in trials[0][arm][0]:
            values = [[r[key] for r in t[arm]] for t in trials]
            require(all(len(v) == 6 for v in values), 'incomplete trials')
            stats = {name: distribution(v) for name, v in zip(names, values)}
            if key.endswith('_ms'):
                require(all(x > 0 for sample in values for x in sample), 'missing timing')
                for i in (0, 2):
                    stats['delta_pct_'+names[i]] = distribution(
                        [100*(b/a-1) for a, b in zip(values[i], values[1])])
            report[arm][key] = stats
    return report


def load(root, comparator=compare, names=RUNS):
    require((root/'complete').is_file() and (root/'exit-status').read_text().strip() == '0',
            'unsuccessful bracket')
    require((root/'services.before').read_bytes() == (root/'services.after').read_bytes(),
            'service state changed')
    configs, runs = [], []
    for name in names:
        path = root/name
        config = json.loads((path/'config.json').read_text())
        require(config['name'] == name and (path/'complete').is_file(), 'incomplete run')
        configs.append(config['provider'])
        runs.append(json.loads((path/'samples.json').read_text()))
    require(configs[0] == configs[2] != configs[1], 'mismatched provider controls')
    return comparator(runs)


if __name__ == '__main__':
    print(json.dumps(load(Path(sys.argv[1])), indent=2))
