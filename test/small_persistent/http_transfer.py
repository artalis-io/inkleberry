# SPDX-License-Identifier: Apache-2.0
"""S-V18 exploratory follow-up. Freeze one wording per task before new scenes."""
import sys

import http_holdout as holdout
import http_prompts as prompts
import http_stability as study
from http_hot import require, run

WORDING = {'position': study.QUESTIONS['position'], 'shape': prompts.BRIEF['shape'],
           'count': 'How many disks are in the image? Answer with only the number word.'}
SETS = ('original', 'alternate')
ARMS = tuple((context, group) for context in prompts.CONTEXTS for group in SETS)


def cases():
    for offset in (0, 1, 3, 2):
        for i in range(6):
            for j, task in enumerate(study.TASKS):
                context, group = ARMS[(offset+i+j) % 4]
                yield task, i, context, group


def sequence():
    for _ in range(2):
        yield 'warm', prompts.key('position', 0, 'direct', 'original'), 16
    for case in cases():
        yield case[2]+'_'+case[3], prompts.key(*case), 16


def fixtures(count):
    requests, expected = {}, {}
    for task in study.TASKS:
        for i in range(6):
            for group in SETS:
                image, answer = study.scene(task, i, alternate=group == 'alternate')
                for context in prompts.CONTEXTS:
                    name = prompts.key(task, i, context, group)
                    requests[name] = prompts.request(count, image, WORDING[task], context)
                    expected[name] = answer
    return requests, expected


def plan(out):
    return holdout.plan(out, sequence)


def exercise(call, out):
    return holdout.exercise(call, out, sequence, prepare=fixtures)


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-transfer', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
