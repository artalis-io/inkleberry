# SPDX-License-Identifier: Apache-2.0
"""S-V19. Matched real-photo classification and text transitions."""
import base64
import json
import os
from pathlib import Path
import sys
from functools import partial
from types import SimpleNamespace

import http_holdout as holdout
from http_hot import body, require, run
from http_prompts import request
from photo_sample import CLASSES, SAMPLE, digest

CONTEXTS = ('direct', 'padded')
QUESTION = ('Which category best describes this photograph? Answer with only one label from '
            'the following list. '+', '.join(CLASSES.values())+'.')


def assets(directory):
    data = (directory/'manifest.json').read_bytes()
    require(digest(data) == SAMPLE, 'validation manifest drift')
    manifest = json.loads(data)
    for name, label in CLASSES.items():
        for i in range(6):
            key = f'{name}-{i}'
            image = (directory/(key+'.jpg')).read_bytes()
            require(digest(image) == manifest[key][1], 'JPEG drift')
            yield key, label.lower(), 'data:image/jpeg;base64,'+base64.b64encode(image).decode()


def pairs():
    # Opposite context on the second pass. Keep paired images 60 trials apart.
    for turn in range(2):
        for i in range(6):
            for j, name in enumerate(CLASSES):
                context = CONTEXTS[(turn+i+j) % 2]
                yield context, name, i


EXTENDED = 256


def sequence(budget=16):
    for _ in range(2):
        yield 'warm', 'essay', 96
    for context, name, i in pairs():
        yield context, f'visual_{name}-{i}_{context}', budget
        yield context, 'essay', 96


def prepare(count, directory):
    requests = {'essay': body(f'Write a detailed 1500-word illustrated history of {holdout.TOPICS[0]} in prose.')}
    expected = {}
    for key, label, image in assets(directory):
        for context in CONTEXTS:
            name = f'visual_{key}_{context}'
            requests[name] = request(count, image, QUESTION, context)
            expected[name] = label
    return requests, expected


def plan(out, budget=16):
    return holdout.plan(out, partial(sequence, budget))


def exercise(call, out, budget=16):
    directory = Path(os.environ['INKLEBERRY_TEST_PHOTOS'])
    return holdout.exercise(call, out, partial(sequence, budget),
                            prepare=lambda count: prepare(count, directory))


if __name__ == '__main__':
    budgets = {'--four-photos': 16, '--four-photo-budget': EXTENDED}
    require(sys.argv[-1] in budgets, 'unknown workload')
    limit = budgets[sys.argv[-1]]
    trial = SimpleNamespace(plan=partial(plan, budget=limit), exercise=partial(exercise, budget=limit))
    run(*sys.argv[1:-1], study=trial, candidate_policy='four-uses')
