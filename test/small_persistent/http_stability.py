# SPDX-License-Identifier: Apache-2.0
"""S-V16. Two identical passes through a mixed singleton workload."""
import math
import sys

import http_holdout as holdout
from http_hot import require, run

TASKS = ('position', 'shape', 'count')
SHAPES = ('circle', 'square', 'triangle')
QUESTIONS = {
    'position': 'Which color is the leftmost disk? Answer only red, green or blue.',
    'shape': 'What shape is shown? Answer only circle, square or triangle.',
    'count': 'How many disks are shown? Answer only two, three or four.',
}


def scene(task, i, *, alternate=False):
    require(task in TASKS and 0 <= i < 6, 'invalid scene')
    colors = holdout.CHARTS[i]
    if alternate:
        colors = colors[::-1]
    if task == 'position':
        shapes = [('circle', color) for color in colors]
        answer = colors[0]
    elif task == 'shape':
        answer = SHAPES[i % 3]
        shapes = [(answer, colors[1])]
    else:
        answer = ('two', 'three', 'four')[i % 3]
        shapes = [('circle', colors[2])]*(2+i % 3)
    radius = (195 if task == 'shape' else 105) + 3*i
    if alternate:
        radius -= 32
    pixels = bytearray()
    for y in range(640):
        line = bytearray(b'\xff'*(1280*3))
        dy = y-(320 if not alternate else 250+26*i)
        if abs(dy) <= radius:
            for j, (kind, color) in enumerate(shapes):
                x = (2*j+1)*640//len(shapes)
                if kind == 'circle':
                    width = math.isqrt(radius**2-dy**2)
                elif kind == 'triangle':
                    width = (radius+dy)//2
                else:
                    width = radius
                line[3*(x-width):3*(x+width+1)] = bytes(holdout.COLORS[color])*(2*width+1)
        pixels.append(0)
        pixels.extend(line)
    return holdout.encode_png(pixels), answer


def fixtures(count):
    base, answers = holdout.fixtures(count)
    requests = {k: base[k] for k in ('essay0', 'chart5', 'essay5', 'half', 'full', 'window')}
    expected = {k: v for k, v in answers.items() if k in requests}
    for task in TASKS:
        for i in range(6):
            key = f'visual_{task}{i}'
            image, expected[key] = scene(task, i)
            requests[key] = holdout.padded(count, 1024, 'Ignore the records. '+QUESTIONS[task],
                                           image=image)
    return requests, expected


def sequence():
    yield 'warm', 'essay0', 96
    yield 'warm', 'essay0', 96
    for _ in range(2):
        for i in range(6):
            for task in TASKS:
                yield task, f'visual_{task}{i}', 16
            # Reproduce the immediate lead-in to the S-V15 stress requests.
            for key, budget in [('essay5', 96), ('chart5', 16), ('essay5', 96),
                                ('half', 24), ('full', 24), ('window', 512), ('essay0', 96)]:
                yield key, key, budget


def plan(out):
    return holdout.plan(out, sequence)


def exercise(call, out):
    return holdout.exercise(call, out, sequence, prepare=fixtures)


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-stability', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
