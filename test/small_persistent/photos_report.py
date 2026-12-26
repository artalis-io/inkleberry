# SPDX-License-Identifier: Apache-2.0
"""S-V19 and S-V20. Preserve all exact label misses and separate them from policy drift."""
import hashlib
import json
from pathlib import Path
import sys

import hot_report
import http_photos as study
from cap_report import verify_workers
from displacement import groups
from answers_report import output
from vision_channels import EOS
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


ORIGINAL = 'c354a56574650debdca532f2ea7253a18bfc3befdfd27ceacb245ba15abaec83'
INPUTS = '2668a57682b280e0b88023208ebfc70f9f0c91f11a11a79a261af8fa82604518'


def baseline(previous, manifest, providers):
    data = (previous/'photos.json').read_bytes()
    require(hashlib.sha256(data).hexdigest() == ORIGINAL, 'S-V19 report drift')
    frozen = json.loads(data)
    require(frozen['providers'] == providers, 'provider drift')
    worker = previous/'photos/control1'
    inputs = (worker/'inputs.json').read_bytes()
    require(hashlib.sha256(inputs).hexdigest() == INPUTS and json.loads(inputs) == manifest,
            'S-V19 prompt drift')
    prefixes = {}
    for (row, steps, _), event in zip(groups(worker), study.plan(worker), strict=True):
        arm, key, m = event
        require((row['arm'], row['key'], row['m']) == event and row['n'] == manifest[key][0],
                'S-V19 request drift')
        if key != 'essay':
            require(m == 16 or steps[-1][-1] == EOS, 'S-V19 early cutoff')
        tokens = output(steps)
        require(prefixes.setdefault(key, tokens) == tokens, 'S-V19 repeat drift')
    return prefixes, frozen['failures']


def outcome(prefix, steps, answer, grade):
    require(output(steps[:16]) == prefix, 'S-V19 output prefix drift')
    if not grade['complete']:
        return 'limited'
    if grade['passed']:
        return 'exact'
    if answer.strip().lower() in {v.lower() for v in study.CLASSES.values()}:
        return 'wrong_label'
    return 'non_label'


def report(root, directory, previous=None):
    budget = study.EXTENDED if previous else 16
    plans = [study.plan(root/name, budget) for name in RUNS]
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
    grades, signatures, changes = {}, {}, {}
    if previous:
        prefixes, misses = baseline(previous, manifest, providers)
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
                if previous:
                    require(output(steps) == prefixes[key], 'text replay drift')
                continue
            require(row['n'] == 1024 if arm == 'padded' else 0 < row['n'] < 1024, 'context drift')
            grade = verify_case(answer, [s[-1] for s in steps], expected[key], budget)
            if previous:
                result = outcome(prefixes[key], steps, answer['answer'], grade)
                if key in misses or not grade['passed']:
                    entry = dict(original_miss=key in misses, outcome=result, tokens=m)
                    require(changes.setdefault(key, entry) == entry, 'outcome drift')
            require(grades.setdefault(key, grade) == grade, 'grade drift')
    scores = hot_report.load(root, lambda runs: summarize(runs, grades))
    evidence = dict(calls=check_steps(root), providers=providers, sample=study.SAMPLE, results=scores,
                    failures=sorted(k for k, v in grades.items() if not v['passed']),
                    resources={name: resources(root/name) for name in RUNS})
    if previous:
        evidence.update(budget=budget, original=ORIGINAL, changes=changes)
    return evidence


if __name__ == '__main__':
    require(len(sys.argv) in (3, 4), 'expected run, photos and optional S-V19 directory')
    evidence = report(*map(Path, sys.argv[1:]))
    print(json.dumps(evidence, indent=2))
    require(not evidence['failures'], 'exact photo label failure')
