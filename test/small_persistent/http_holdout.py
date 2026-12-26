# SPDX-License-Identifier: Apache-2.0
"""S-V8 held-out singleton replication. Launch only under qualify-vision.sh."""
import base64
import hashlib
import itertools
import json
from pathlib import Path
import struct
import sys
import zlib

import hot_report
from http_hot import CHAT, RUNS, body, require, run

# Fixed before measuring. Each color and position wins twice.
COLORS = {'red': (213, 37, 45), 'green': (18, 150, 66), 'blue': (32, 90, 211)}
CHARTS = tuple(itertools.permutations(COLORS))
ARMS = ('repeat', 'novel')
TOPICS = ('ancient shipbuilding', 'lunar geology', 'rainforest ecology',
          'public libraries', 'glass manufacturing', 'symphonic composition',
          'bird migration', 'alpine architecture', 'tide prediction',
          'railway signaling', 'soil conservation', 'ceramic glazes')
NEEDLES = {'half': (4096, 'CEDAR-731'), 'full': (8192, 'ONYX-482')}


def chart(index):
    """Render a public synthetic 32 x 16 cell RGB test vector, without font dependencies."""
    require(0 <= index < 12, 'chart index')
    order = CHARTS[index % 6]
    tallest = (2, 2, 1, 0, 1, 0, 0, 0, 2, 1, 2, 1)[index]
    if index < 6:
        heights = [185 + index*9, 325 - index*9]
        heights.insert(tallest, 490 + index*7)
    else:
        heights = [420 - index*7, 85 + index*6]
        heights.insert(tallest, 555 - index*5)
    pixels = bytearray()
    for y in range(640):
        line = bytearray(b'\xff' * (3*1280))
        if 575 <= y < 581:
            line[3*60:3*1220] = b'\x30' * (3*1160)
        for col, height in enumerate(heights):
            if 575-height <= y < 575:
                x = 130 + col*400
                line[3*x:3*(x+220)] = bytes(COLORS[order[col]]) * 220
        pixels.append(0)
        pixels.extend(line)

    return encode_png(pixels), order[tallest]


def encode_png(pixels):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag+data))
    header = struct.pack('>IIBBBBB', 1280, 640, 8, 2, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def sequence():
    yield 'warm', 'essay0', 96
    yield 'warm', 'essay0', 96
    for i in range(6):
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            yield arm, f'essay{i}', 96
            yield arm, f'chart{i}', 16
            yield arm, f'essay{i if arm == "repeat" else i+6}', 96
    for key in NEEDLES:
        yield 'stress', key, 24
    yield 'stress', 'window', 512
    yield 'stress', 'essay0', 96


def padded(count, target, question, *, image=None, needle=None):
    """Size the final rendered chat including framing and any image with the actual tokenizer."""
    def render(text):
        if image is None:
            return body(text)
        return body([dict(type='image_url', image_url=dict(url=image)), dict(type='text', text=text)])

    def build(rows, pad):
        content = [f'{i:03d} {(37*i+17)%997:03d} {(53*i+29)%991:03d}\n' for i in range(rows)]
        if needle:
            content.insert(rows//2, f'The archive verification code is {needle}.\n')
        return render('Archive records follow.\n' + ''.join(content) + 'End of records.' + ' ok'*pad + '\n' + question)

    # A row typically costs six tokens. Recount instead of assuming a fixed segmentation.
    rows = target//7
    for _ in range(12):
        gap = target - count(build(rows, 0))
        if 0 <= gap < 64:
            break
        rows = max(0, rows + (gap//7 or 1))
    require(0 <= gap < 64, 'row fitting failed')
    for _ in range(4):
        request = build(rows, gap)
        delta = target - count(request)
        if not delta:
            return request
        gap += delta
        require(0 <= gap <= 80, 'padding out of range')
    raise ValueError('prompt count mismatch')


def fixtures(count, chart_count=6):
    requests, expected = {}, {}
    for i, topic in enumerate(TOPICS):
        requests[f'essay{i}'] = body(f'Write a detailed 1500-word illustrated history of {topic} in prose.')
    for i in range(chart_count):
        url, answer = chart(i)
        key = f'chart{i}'
        requests[key] = padded(count, 1024, 'Ignore the records. What color is the tallest bar '
                               'in the image? Answer with only the color name.', image=url)
        expected[key] = answer
    for key, (length, code) in NEEDLES.items():
        requests[key] = padded(count, length, 'What is the archive verification code? '
                               'Copy just the exact code, including the hyphen.', needle=code)
        expected[key] = code
    requests['window'] = padded(count, 8192, 'Ignore the archive records. Write a 2000-word '
                                'story about a statistician who discovers the meaning of this chart. '
                                'Use detailed scenes and dialogue.', image=chart(3)[0])
    return requests, expected


def plan(out, schedule=sequence):
    evidence = json.loads((out/'answers.json').read_text())
    require(len(evidence) == len(list(schedule())), 'missing responses')
    result = []
    for (arm, key, budget), row in zip(schedule(), evidence):
        require((row['arm'], row['key']) == (arm, key) and 3 <= row['generated'] <= budget,
                'unexpected answer')
        result.append((arm, key, row['generated']))
    return result


def exercise(call, out, schedule=sequence, chart_count=6, prepare=None):
    def count(request):
        return call('/tokenize', request)['count']

    requests, expected = fixtures(count, chart_count) if prepare is None else prepare(count)
    inputs = {k: (count(v), hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest())
              for k, v in requests.items()}
    (out/'inputs.json').write_text(json.dumps(inputs, sort_keys=True))
    answers, refs, responses = [], {}, []
    for arm, key, budget in schedule():
        print(arm, key, flush=True)
        result = call(CHAT, dict(requests[key], temperature=0, max_tokens=budget))
        choice, usage = result['choices'][0], result['usage']
        n, m = inputs[key][0], usage['completion_tokens']
        require(n == usage['prompt_tokens'], 'usage drift')
        require(choice == refs.setdefault(key, choice), 'replay drift')
        answer = choice['message']['content'].strip()
        if key in expected:
            value = answer.lower() if key.startswith(('chart', 'visual_')) else answer
            passed = choice['finish_reason'] == 'stop' and value == expected[key]
            print(key, repr(answer), passed, flush=True)
        else:
            passed = (choice['finish_reason'] == 'length' and m == budget
                      and len(set(answer.split())) >= 16)
        answers.append(dict(arm=arm, key=key, generated=m, passed=passed, answer=answer))
        responses.append((n, choice))
        (out/'answers.json').write_text(json.dumps(answers, indent=2))
    return responses


def report(root, names=RUNS, schedule=sequence):
    def compare(runs):
        plans = [plan(root/name, schedule) for name in names]
        inputs = [(root/name/'inputs.json').read_bytes() for name in names]
        require(inputs[0] == inputs[1] == inputs[2] and plans[0] == plans[1] == plans[2], 'input drift')
        manifest = json.loads(inputs[0])
        require(set(manifest) == {key for _, key, _ in schedule()}, 'fixture set')
        failures, stress, references = {}, {}, {}
        for name, run_rows, order in zip(names, runs, plans):
            require(len(order) == len(run_rows), 'incomplete run')
            answers = json.loads((root/name/'answers.json').read_text())
            failures[name] = [row['key'] for row in answers if not row['passed']]
            stress[name] = {}
            for row, (arm, key, m) in zip(run_rows, order):
                n, digest = manifest[key]
                require(n == row['n'] and len(bytes.fromhex(digest)) == 32, 'input manifest')
                require(references.setdefault(key, row['signature']) == row['signature'],
                        'routing or output drift')
                if arm == 'stress':
                    stress[name][key] = dict(prefill_ms=row['prefill']['ns']/1e6,
                                             decode_ms=row['decode']['ns']/1e6)
                require((row['arm'], row['key'], row['m']) == (arm, key, m), 'schedule drift')
                if key.startswith('chart'):
                    require(row['n'] == 1024, 'image count')
                if key in NEEDLES or key == 'window':
                    require(row['n'] == (8192 if key == 'window' else NEEDLES[key][0]), 'context')
        end = next(i for i, row in enumerate(order) if row[0] == 'stress')
        return dict(failures=failures, stress=stress, timing=hot_report.compare(
            [rows[:end] for rows in runs], ARMS, order[:end], names))
    return hot_report.load(root, compare, names)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        print(json.dumps(report(Path(sys.argv[2])), indent=2))
    else:
        run(*sys.argv[1:], study=sys.modules[__name__])
