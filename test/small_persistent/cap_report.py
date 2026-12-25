# SPDX-License-Identifier: Apache-2.0
"""S-V10. Compare one capped candidate to both controls on either workload."""
import json
from pathlib import Path
import sys

import displacement
import hot_report
import http_holdout
from http_hot import HOT_RUNS, RUNS, require


def verify_order(root, holdout):
    return verify_workers(root, ('hot1', *RUNS, 'hot2'),
                          ('half-score', 'default', 'absent-cap-3', 'default', 'half-score'),
                          42 if holdout else 56)


def verify_workers(root, names, policies, count):
    ledger = [json.loads(line) for line in (root/'ledger.jsonl').read_text().splitlines()]
    require([row['name'] for row in ledger] == list(names), 'worker order')
    providers = {}
    for row, name, policy in zip(ledger, names, policies, strict=True):
        config = json.loads((root/name/'config.json').read_text())
        require(config == dict(name=name, policy=policy, context=8704, provider=row['provider'])
                and all(row[k] == v for k, v in config.items())
                and row['requests'] == count, 'worker configuration')
        require(providers.setdefault(policy, row['provider']) == row['provider'], 'control drift')
    require(len(set(providers.values())) == len(set(policies)), 'duplicate policies')
    return providers


def report(root, holdout):
    result = dict(providers=verify_order(root, holdout))
    for label, names in [('default', RUNS), ('half', HOT_RUNS)]:
        if holdout:
            comparison = http_holdout.report(root, names)
            require(not any(comparison['failures'].values()), 'failed quality check')
        else:
            def compare(rows):
                return hot_report.compare(rows, names=names)
            comparison = dict(timing=hot_report.load(root, compare, names))
        comparison['displacement'] = displacement.attribution(root, holdout, names)
        result[label] = comparison
    return result


if __name__ == '__main__':
    _, charts, short = sys.argv
    a = report(Path(charts), True)
    b = report(Path(short), False)
    require(a['providers'] == b['providers'], 'workload binary drift')
    print(json.dumps(dict(charts=a, short=b), indent=2))
