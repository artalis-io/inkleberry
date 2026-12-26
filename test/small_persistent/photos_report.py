# SPDX-License-Identifier: Apache-2.0
"""S-V19. Preserve all exact label misses and separate them from policy drift."""
import hashlib
import json
from pathlib import Path
import sys

import hot_report
import http_photos as study
from cap_report import verify_workers
from displacement import groups
from four_report import POLICIES
from http_hot import RUNS, require
from prompts_report import timing, verify_case
from stability_report import change, check_steps, resources


def summarize(runs, grades):
    report = {}
    for context in study.CONTEXTS:
        by_worker = []
        for rows in runs:
            pairs = [(rows[i], rows[i+1]) for i in range(2, len(rows), 2)
                     if rows[i]['arm'] == context]
            require(len(pairs) == 60 and all(b['arm'] == context and b['key'] == 'essay'
                                            for _, b in pairs), 'pair drift')
            photos = timing([a for a, _ in pairs])
            essays = timing([b for _, b in pairs])
            by_worker.append(dict(image_prefill=photos['prefill'], image_decode=photos['decode'],
                                  follow_prefill=essays['prefill'], follow_decode=essays['decode'],
                                  pair=[a+b for a, b in zip(photos['total'], essays['total'])]))
        metrics = {}
        for phase in by_worker[0]:
            values = [w[phase] for w in by_worker]
            metrics[phase] = dict(ms={name: hot_report.distribution(row)
                                      for name, row in zip(RUNS, values)},
                                  delta_pct={RUNS[i]: change(values[i], values[1]) for i in (0, 2)})
        counts = {}
        for name, label in study.CLASSES.items():
            items = [grades[f'visual_{name}-{i}_{context}'] for i in range(6)]
            counts[label] = dict(correct=sum(x['passed'] for x in items),
                                 limited=sum(not x['complete'] for x in items))
        report[context] = dict(timing=metrics, classes=counts,
                               correct=sum(x['correct'] for x in counts.values()),
                               limited=sum(x['limited'] for x in counts.values()))
    return report


def report(root, directory):
    plans = [study.plan(root/name) for name in RUNS]
    require(plans[0] == plans[1] == plans[2], 'length drift')
    providers = verify_workers(root, RUNS, POLICIES, len(plans[0]))
    manifest = json.loads((root/'control1/inputs.json').read_text())
    require(set(manifest) == {key for _, key, _ in plans[0]}, 'input set')
    expected = {}
    for photo, label, url in study.assets(directory):
        direct = study.request(None, url, study.QUESTION, 'direct')
        digest = hashlib.sha256(json.dumps(direct, sort_keys=True).encode()).hexdigest()
        require(manifest[f'visual_{photo}_direct'][1] == digest, 'direct prompt drift')
        for context in study.CONTEXTS:
            expected[f'visual_{photo}_{context}'] = label
    grades, signatures = {}, {}
    for name in RUNS:
        worker = root/name
        require(json.loads((worker/'inputs.json').read_text()) == manifest, 'input drift')
        answers = json.loads((worker/'answers.json').read_text())
        for (row, steps, _), event, answer in zip(groups(worker), plans[0], answers, strict=True):
            arm, key, m = event
            require((row['arm'], row['key'], row['m']) == event and manifest[key][0] == row['n'],
                    'request drift')
            require(signatures.setdefault(key, row['signature']) == row['signature'], 'output drift')
            if key == 'essay':
                require(answer['passed'] and m == 96, 'text replay failure')
                continue
            require(row['n'] == 1024 if arm == 'padded' else 0 < row['n'] < 1024, 'context drift')
            grade = verify_case(answer, [s[-1] for s in steps], expected[key])
            require(grades.setdefault(key, grade) == grade, 'grade drift')
    scores = hot_report.load(root, lambda runs: summarize(runs, grades))
    return dict(calls=check_steps(root), providers=providers, sample=study.SAMPLE, results=scores,
                failures=sorted(k for k, v in grades.items() if not v['passed']),
                resources={name: resources(root/name) for name in RUNS})


if __name__ == '__main__':
    _, root, directory = sys.argv
    evidence = report(Path(root), Path(directory))
    print(json.dumps(evidence, indent=2))
    require(not evidence['failures'], 'exact photo label failure')
