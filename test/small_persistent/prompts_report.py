# SPDX-License-Identifier: Apache-2.0
"""S-V18. Matched prompt timing, strict answers and S-V16 prefix verification."""
import json
from pathlib import Path
import sys

import displacement
import hot_report
import http_prompts as study
import http_stability
import vision_channels
from answers_report import output
from cap_report import verify_workers
from four_report import POLICIES
from http_hot import RUNS, require
from stability_report import change, check_steps, resources


def timing(rows):
    stages = {phase: [r[phase]['ns']/1e6 for r in rows] for phase in ('prefill', 'decode')}
    stages['total'] = [a+b for a, b in zip(stages['prefill'], stages['decode'])]
    return stages


def summarize(runs, grades, arms=study.ARMS):
    indexed = [{r['key']: r for r in rows[2:]} for rows in runs]
    result = {}
    for context, style in arms:
        def names(s):
            return [study.key(task, i, context, s) for task in study.TASKS for i in range(6)]
        keys = names(style)
        rows = [[index[k] for k in keys] for index in indexed]
        measurements = [timing(group) for group in rows]
        originals = [timing([index[k] for k in names('original')]) for index in indexed]
        stats = {}
        for phase in measurements[0]:
            data = [v[phase] for v in measurements]
            stats[phase] = dict(ms={name: hot_report.distribution(values)
                                    for name, values in zip(RUNS, data)},
                                vs_original_pct={name: change(ref[phase], values)
                                                 for name, ref, values in zip(RUNS, originals, data)},
                                vs_default_pct={RUNS[i]: change(data[i], data[1]) for i in (0, 2)})
        stats['correct'] = {task: sum(grades[study.key(task, i, context, style)]['passed']
                                      for i in range(6)) for task in study.TASKS}
        stats['limited'] = sum(not grades[k]['complete'] for k in keys)
        stats['positions'] = hot_report.distribution([r['n'] for r in rows[0]])
        stats['generated'] = sum(r['m'] for r in rows[0])
        result[context+'_'+style] = stats
    return result


def verify_case(answer, ids, target, budget=16):
    _, complete = vision_channels.sections(ids)
    require(len(ids) <= budget and (complete or len(ids) == budget), 'invalid output length')
    passed = complete and answer['answer'].strip().lower() == target
    require(passed == answer['passed'], 'strict grade drift')
    return dict(passed=passed, complete=complete)


def report(root, previous, trial=study):
    path = previous/'answers.json'
    require(displacement.digest(path) == vision_channels.REPORTS['answers'], 'S-V16 report drift')
    baseline = previous/'answers/control1'
    require(displacement.digest(baseline/'inputs.json') == vision_channels.INPUTS['answers'],
            'S-V16 inputs')
    original = json.loads((baseline/'inputs.json').read_text())
    prefixes = {r['key']: output(steps[:16]) for r, steps, _ in displacement.groups(baseline)}
    plans = [trial.plan(root/name) for name in RUNS]
    require(plans[0] == plans[1] == plans[2], 'length drift')
    providers = verify_workers(root, RUNS, POLICIES, len(plans[0]))
    require(providers == json.loads(path.read_text())['providers'], 'binary drift')
    manifest = json.loads((root/'control1/inputs.json').read_text())
    cases = {study.key(*case): case for case in trial.cases()}
    require(set(manifest) == set(cases) and len({v[1] for v in manifest.values()}) == len(cases),
            'fixture set')
    targets = {k: http_stability.scene(task, i, alternate=style == 'alternate')[1]
               for k, (task, i, _, style) in cases.items()}
    grades, signatures = {}, {}
    for name in RUNS:
        worker = root/name
        require(json.loads((worker/'inputs.json').read_text()) == manifest, 'input drift')
        answers = json.loads((worker/'answers.json').read_text())
        for (row, steps, _), expected, answer in zip(displacement.groups(worker), plans[0],
                                                    answers, strict=True):
            arm, key, m = expected
            task, i, context, style = cases[key]
            require((row['arm'], row['key'], row['m']) == expected and row['n'] == manifest[key][0],
                    'request drift')
            require(row['n'] == 1024 if context == 'padded' else 512 < row['n'] < 1024, 'context')
            require(signatures.setdefault(key, row['signature']) == row['signature'], 'choice drift')
            if style == 'original' and (trial is study or task == 'position'):
                old = f'visual_{task}{i}' + ('_direct' if context == 'direct' else '')
                require(original[old] == manifest[key] and prefixes[old] == output(steps),
                        'original input or output drift')
            grade = verify_case(answer, [s[-1] for s in steps], targets[key])
            require(grades.setdefault(key, grade) == grade, 'grade drift')
    arms = hot_report.load(root, lambda runs: summarize(runs, grades, trial.ARMS))
    styles = study.STYLES if trial is study else trial.SETS
    qualified = [style for style in styles if all(
        grades[study.key(task, i, context, style)]['passed']
        for task in study.TASKS for i in range(6) for context in study.CONTEXTS)]
    return dict(calls=check_steps(root), providers=providers, arms=arms, qualified=qualified,
                grades=grades, resources={name: resources(root/name) for name in RUNS})


if __name__ == '__main__':
    import http_transfer
    _, root, previous, mode = sys.argv
    require(mode in ('prompts', 'transfer'), 'unknown experiment')
    evidence = report(Path(root), Path(previous), study if mode == 'prompts' else http_transfer)
    print(json.dumps(evidence, indent=2))
    if mode == 'prompts':
        require(evidence['qualified'], 'no formulation passed all 36 cases')
    else:
        require(len(evidence['qualified']) == 2, 'task wording failed transfer')
