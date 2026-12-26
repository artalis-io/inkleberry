# SPDX-License-Identifier: Apache-2.0
"""S-V19. Matched real-photo classification and text transitions."""
import base64
import json
import os
from pathlib import Path
import sys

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


def sequence():
    for _ in range(2):
        yield 'warm', 'essay', 96
    for context, name, i in pairs():
        yield context, f'visual_{name}-{i}_{context}', 16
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


def plan(out):
    return holdout.plan(out, sequence)


def exercise(call, out):
    directory = Path(os.environ['INKLEBERRY_TEST_PHOTOS'])
    return holdout.exercise(call, out, sequence, prepare=lambda count: prepare(count, directory))


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-photos', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
