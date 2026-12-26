# SPDX-License-Identifier: Apache-2.0
"""S-V16 follow-up only. Preserve strict grading and verify original token prefixes."""
import json
from pathlib import Path
import sys

import displacement
import hot_report
import http_answers
from cap_report import verify_workers
from four_report import POLICIES
from http_hot import RUNS, require
from stability_report import check_steps


def output(steps):
    return [(s[0], s[-1]) for s in steps]


def report(root, original):
    plans = [http_answers.plan(root/name) for name in RUNS]
    require(plans[0] == plans[1] == plans[2], 'response length drift')
    providers = verify_workers(root, RUNS, POLICIES, len(plans[0]))
    previous = json.loads((original/'control1/inputs.json').read_text())
    manifest = json.loads((root/'control1/inputs.json').read_text())
    require(set(manifest) == {key for _, key, _ in plans[0]}, 'input set')
    grades, signatures = {}, {}
    hot_report.load(root, lambda runs: None)
    for name in RUNS:
        worker = root/name
        config = json.loads((original/name/'config.json').read_text())
        require(config['provider'] == providers[config['policy']], 'binary drift')
        require(json.loads((worker/'inputs.json').read_text()) == manifest, 'input drift')
        prefixes = {r['key']: output(steps) for r, steps, _ in displacement.groups(original/name)
                    if r['key'].startswith('visual_')}
        answers = json.loads((worker/'answers.json').read_text())
        grades[name] = {}
        for (row, steps, _), expected, answer in zip(displacement.groups(worker), plans[0],
                                                    answers, strict=True):
            arm, key, m = expected
            require((row['arm'], row['key'], row['m']) == expected and row['n'] == manifest[key][0],
                    'request drift')
            require(signatures.setdefault(key, row['signature']) == row['signature'], 'choice drift')
            if arm == 'extended':
                require(previous[key] == manifest[key], 'padded prompt drift')
                require(output(steps[:16]) == prefixes[key], 'original output prefix drift')
            grades[name][key] = dict(passed=answer['passed'], tokens=m, positions=row['n'])
    require(grades['control1'] == grades['control2'] == grades['candidate'], 'grade drift')
    return dict(calls=check_steps(root), grades=grades['candidate'], providers=providers)


if __name__ == '__main__':
    _, root, original = sys.argv
    result = report(Path(root), Path(original))
    print(json.dumps(result, indent=2))
    require(all(r['passed'] for r in result['grades'].values()), 'quality failure')
