# SPDX-License-Identifier: Apache-2.0
"""S-V16 follow-up. Preserve the original inputs and test a direct-image arm."""
import sys

import http_holdout as holdout
import http_stability as study
from http_hot import body, require, run


def sequence():
    for i in range(6):
        for task in study.TASKS:
            for arm in ('extended', 'direct'):
                key = f'visual_{task}{i}'
                yield arm, key if arm == 'extended' else key+'_direct', 256


def fixtures(count):
    base, answers = study.fixtures(count)
    requests, expected = {}, {}
    for task in study.TASKS:
        for i in range(6):
            key = f'visual_{task}{i}'
            requests[key] = base[key]
            image, answer = study.scene(task, i)
            requests[key+'_direct'] = body([
                dict(type='image_url', image_url=dict(url=image)),
                dict(type='text', text=study.QUESTIONS[task])])
            expected[key] = expected[key+'_direct'] = answers[key]
            require(answer == answers[key], 'target drift')
    return requests, expected


def plan(out):
    return holdout.plan(out, sequence)


def exercise(call, out):
    return holdout.exercise(call, out, sequence, prepare=fixtures)


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-answers', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
