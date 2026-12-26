# SPDX-License-Identifier: Apache-2.0
"""S-V18. Fixed 16-token budget, paired image questions and balanced prompt order."""
import sys

import http_holdout as holdout
import http_stability as study
from http_hot import body, require, run

TASKS = study.TASKS
STYLES = ('original', 'brief', 'label')
CONTEXTS = ('direct', 'padded')
ARMS = tuple((context, style) for context in CONTEXTS for style in STYLES)
BRIEF = {
    'position': 'What color is the leftmost disk in the image? Answer with only the color name.',
    'shape': 'What shape is in the image? Answer with only the shape name.',
    'count': 'How many disks are in the image? Answer with only the number spelled out in English.',
}
LABELS = {
    'position': 'Color of the leftmost disk (red, green, blue)',
    'shape': 'Shape (circle, square, triangle)',
    'count': 'Number of disks (two, three, four)',
}


def question(task, style):
    if style == 'original':
        return study.QUESTIONS[task]
    if style == 'brief':
        return BRIEF[task]
    require(style == 'label', 'unknown prompt')
    return 'Reply with one lowercase word. No explanation.\n'+LABELS[task]+'?'


def cases():
    # Each image sees every arm once. Each task has one case per arm
    # per round, with all ordered arm transitions across its six images.
    for offset in (0, 1, 5, 2, 4, 3):
        for i in range(6):
            for j, task in enumerate(TASKS):
                context, style = ARMS[(offset+i+2*j) % 6]
                yield task, i, context, style


def key(task, i, context, style):
    return f'visual_{task}{i}_{context}_{style}'


def sequence():
    for _ in range(2):
        yield 'warm', key('position', 0, 'direct', 'original'), 16
    for case in cases():
        yield case[2]+'_'+case[3], key(*case), 16


def request(count, image, prompt, context):
    if context == 'direct':
        return body([dict(type='image_url', image_url=dict(url=image)),
                     dict(type='text', text=prompt)])
    require(context == 'padded', 'unknown context')
    return holdout.padded(count, 1024, 'Ignore the records. '+prompt, image=image)


def fixtures(count):
    requests, expected = {}, {}
    for task in TASKS:
        for i in range(6):
            image, answer = study.scene(task, i)
            for context, style in ARMS:
                name = key(task, i, context, style)
                prompt = question(task, style)
                requests[name] = request(count, image, prompt, context)
                expected[name] = answer
    return requests, expected


def plan(out):
    return holdout.plan(out, sequence)


def exercise(call, out):
    return holdout.exercise(call, out, sequence, prepare=fixtures)


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-prompts', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
