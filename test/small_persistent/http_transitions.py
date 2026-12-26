# SPDX-License-Identifier: Apache-2.0
"""S-V5. Run under qualify-vision.sh with an unmodified or diagnostic provider."""
import base64
import hashlib
import json
from pathlib import Path
import sys

from http_vision import CHAT, EXPECTED, QUESTIONS, body, client, main, require

SUITE = '17552e6eb93e3b4b482839bfb4dd398a3b4ea2adcbf3bfcca45005a2d1e91dee'
LOGO = '4215ce4b9a0d9154ae49feffb1ac5f7fad2cebda9187d0edf5abcfd01f97a8c9'
ORDER = ('image', 'text', 'text', 'image') * 3
PROBE = body('List the numbers from one to thirty in English.')


def picture(path, digest, question):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'fixture drift')
    url = 'data:image/png;base64,' + base64.b64encode(raw).decode()
    return body([dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=question)])


def quality(root):
    raw = (root / 'suite.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUITE, 'suite drift')
    for case in json.loads(raw)['cases']:
        asset, = case['images']
        if asset['file'].endswith('-crop.png'):
            yield case, picture(root / asset['file'], asset['sha256'], case['question'])


def matched_text(count, target):
    # Deterministic varied text. Use the actual host tokenizer to fill the remaining cells.
    text = ''.join(f'Route {i} leaves {city} at {i+6}:15 with {i*7} crates. '
                   for i, city in enumerate('Paris Berlin Boston Tokyo Madrid Lisbon Rome Oslo '
                                             'Prague London Seoul Vienna Dublin Lyon Milan Lima '
                                             'Athens Sydney Denver Toronto'.split()))
    suffix = 'List every city mentioned above in order, one city per line.'
    missing = target - count(body(text + suffix))
    require(0 <= missing <= target, 'text too long')
    request = body(text + 'blue ' * missing + suffix)
    require(count(request) == target, 'unmatched token counts')
    return request


def exercise(call, suite):
    def count(request):
        return call('/tokenize', request)['count']

    def generate(request, length, tokens):
        result = call(CHAT, dict(request, temperature=0, max_tokens=length))
        require(result['usage']['prompt_tokens'] == tokens, 'count mismatch')
        choice = result['choices'][0]
        return choice['message'], result['usage']['completion_tokens'], choice['finish_reason']

    image = picture(Path('logo-small.png'), LOGO, QUESTIONS['name'])
    require(count(image) == 540 and count(PROBE) == 25, 'prompt drift')
    prefixes = {'image': image, 'text': matched_text(count, 540)}
    baseline = generate(PROBE, 32, 25)
    require(baseline[1] == 32, 'short probe')
    require(generate(PROBE, 32, 25) == baseline, 'warmup drift')
    references = {}
    for arm in ORDER:
        print(arm, flush=True)
        answer = generate(prefixes[arm], 8, 540)
        require(answer[1] == 8 and references.setdefault(arm, answer) == answer, 'prefix drift')
        if arm == 'image':
            require(answer[0]['content'].strip() == EXPECTED['name'], 'logo drift')
        for _ in range(2):
            require(generate(PROBE, 32, 25) == baseline, 'text drift')
    scores = []
    if suite:
        for case, request in quality(suite):
            message, _, finish = generate(request, 96, count(request))
            answer = message['content'].strip()
            scores.append(dict(case=case['id'], expected=case['answer'], answer=answer,
                               passed=finish == 'stop' and answer == case['answer']))
        require(len(scores) == 9, 'missing quality cases')
    return scores


def analyze(lines, trace):
    done, steps = [], []
    for line in lines:
        if line.startswith('{'):
            event = json.loads(line)
            if event.get('event') == 'finished':
                require(event['cleanup_complete'] and event['outcome'] in ('completed', 'output_limit'),
                        'failed retirement')
                done.append(event)
        elif line.startswith('sv5 '):
            steps.append(tuple(map(int, line.split()[1:])))
    require(len(done) == 2 + 3*len(ORDER) + (0 if trace else 9), 'request count')
    report, outputs = [], {}
    offset = 0
    for i, row in enumerate(done[:2 + 3*len(ORDER)]):
        trial, slot = divmod(i-2, 3)
        arm = ORDER[trial] if i >= 2 else 'warmup'
        label = ('prefix', 'first', 'repeat')[slot] if i >= 2 else 'warmup'
        n, m = (540, 8) if label == 'prefix' else (25, 32)
        require((row['input_tokens'], row['output_tokens']) == (n, m), 'unexpected geometry')
        sample = dict(trial=trial, arm=arm, label=label, first_ns=row['first_output_ns'],
                      run_ns=row['run_ns'], queue_ns=row['queue_ns'])
        if trace:
            group = steps[offset:offset+m]
            offset += m
            require([s[0] for s in group] == [n] + [1]*(m-1), 'step alignment')
            ids = [s[4] for s in group]
            require(outputs.setdefault(arm if n == 540 else 'probe', ids) == ids, 'token drift')
            for phase, batch in [('prefill', group[:1]), ('decode', group[1:])]:
                for j, field in enumerate(('ns', 'uploads', 'bytes'), 1):
                    sample[phase + '_' + field] = sum(s[j] for s in batch)
        report.append(sample)
    require(offset == len(steps), 'unexpected trace data')
    return report


if __name__ == '__main__':
    server, provider, model, directory, mode = sys.argv[1:]
    trace = mode == '--trace'
    out = Path(directory)

    def run(port, key):
        results = exercise(client(port, key), None if trace else Path(mode))
        (out / 'quality.json').write_text(json.dumps(results, indent=2))

    def validate(path):
        with path.open() as log:
            report = analyze(log, trace)
        (out / 'samples.json').write_text(json.dumps(report, indent=2))

    main(server, provider, model, directory, exercise=run, validate=validate)
