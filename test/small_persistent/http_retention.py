# SPDX-License-Identifier: Apache-2.0
"""S-V6 singleton retention capture. Run only under qualify-vision.sh."""
import json
from pathlib import Path
import sys

from http_transitions import (CHAT, EXPECTED, LOGO, PROBE, QUESTIONS, body, client, main,
                              matched_text, picture, quality, require)

# Rotate a balanced Latin square. Each arm occurs once per position and
# follows every other arm once within the six blocks.
ARMS = {
    'logo': (540, 8), 'routes': (540, 8), 'short': (128, 8),
    'dispatch': (561, 7), 'list': (561, 7), 'warehouse': (561, 7),
}
ORDER = [tuple(ARMS)[(i+j) % 6] for i in range(6) for j in (0, 1, 5, 2, 4, 3)]


def schedule():
    yield 'probe', 25, 32
    yield 'probe', 25, 32
    for arm in ORDER:
        yield arm, *ARMS[arm]
        yield 'probe', 25, 32
        yield 'probe', 25, 32


def exercise(call, suite):
    def count(request):
        return call('/tokenize', request)['count']

    start = 'Paris Berlin Lisbon Rome Boston Oslo Madrid London Dublin ' * 3
    suffix = 'List these cities in alphabetical order with duplicates.'
    short = body(start + 'blue ' * (128 - count(body(start + suffix))) + suffix)
    requests = dict(probe=PROBE, short=short, routes=matched_text(count, 540),
                    list=matched_text(count, 561),
                    logo=picture(Path('logo-small.png'), LOGO, QUESTIONS['name']))
    answers = {'logo': EXPECTED['name']}
    for case, request in quality(suite):
        if case['id'].endswith('-departure-crop'):
            key = case['id'].split('-')[0]
            requests[key] = request
            answers[key] = case['answer']
    for key, request in requests.items():
        require(count(request) == (25 if key == 'probe' else ARMS[key][0]), key + ' count')
    references = {}
    for key, n, m in schedule():
        print(key, flush=True)
        result = call(CHAT, dict(requests[key], temperature=0, max_tokens=m))
        usage = result['usage']
        require((usage['prompt_tokens'], usage['completion_tokens']) == (n, m), key + ' usage')
        choice = result['choices'][0]
        require(choice == references.setdefault(key, choice), key + ' response drift')
        if key in answers:
            require(choice['message']['content'].strip() == answers[key], key + ' quality')


def validate(path):
    with path.open() as log:
        done = [r for r in (json.loads(line) for line in log if line.startswith('{'))
                if r.get('event') == 'finished']
    require(len(done) == len(list(schedule())), 'request count')
    for (_, n, m), row in zip(schedule(), done):
        require(row['cleanup_complete'] and row['outcome'] in ('completed', 'output_limit')
                and (row['input_tokens'], row['output_tokens']) == (n, m), 'retirement')


if __name__ == '__main__':
    server, provider, model, directory, fixtures = sys.argv[1:]
    main(server, provider, model, directory, validate=validate,
         exercise=lambda port, key: exercise(client(port, key), Path(fixtures)))
