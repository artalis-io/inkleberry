#!/usr/bin/env python3
"""Authenticated S-V4 loopback comparison. Launch only via qualify-vision.sh."""
# SPDX-License-Identifier: Apache-2.0
import base64
from contextlib import nullcontext
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import time

from vision import QUESTIONS, require

EXPECTED = {'name': 'Inkleberry Finn', 'hat': 'A straw hat.', 'water': 'The character is on water.'}
CHAT = '/v1/chat/completions'
MESSAGES = '/v1/messages'


def body(content):
    return dict(model='inkling-small', messages=[dict(role='user', content=content)])


def client(port, key):
    def call(path, payload, expected=200, disconnect=False):
        headers = {'Content-Type': 'application/json'}
        if expected != 401:
            if path.startswith(MESSAGES):
                headers.update({'x-api-key': key, 'anthropic-version': '2023-06-01'})
            else:
                headers['Authorization'] = 'Bearer ' + key
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=150)
        try:
            start = time.monotonic()
            conn.request('POST', path, json.dumps(payload), headers)
            with conn.getresponse() as response:
                if disconnect:
                    require(response.status == 200 and response.readline().startswith(b'data:'),
                            'no stream before disconnect')
                    return
                raw = response.read()
                require(response.status == expected, (path, response.status, raw[:256]))
                if expected != 200:
                    return
                if payload.get('stream'):
                    lines = [line[6:] for line in raw.splitlines() if line.startswith(b'data: ')]
                    require(lines[-1] == b'[DONE]', 'missing terminal event')
                    events = [json.loads(line) for line in lines[:-1]]
                    answer = ''.join(choice['delta'].get('content') or ''
                                     for e in events for choice in e['choices'])
                    return answer, events[-1]['usage']['prompt_tokens']
                value = json.loads(raw)
                if 'usage' in value:
                    print(json.dumps(dict(path=path, seconds=time.monotonic()-start,
                                          usage=value['usage'])), flush=True)
                return value
        finally:
            conn.close()

    return call


def compare(port, key):
    call = client(port, key)
    logo = Path('logo-small.png').read_bytes()
    require(hashlib.sha256(logo).hexdigest() ==
            '4215ce4b9a0d9154ae49feffb1ac5f7fad2cebda9187d0edf5abcfd01f97a8c9', 'fixture')
    data = base64.b64encode(logo).decode()
    image = dict(type='image_url', image_url=dict(url='data:image/png;base64,' + data))
    source = dict(type='image', source=dict(type='base64', media_type='image/png', data=data))
    text = dict(type='text', text=QUESTIONS['name'])
    greedy = dict(temperature=0, max_tokens=96)
    probe = dict(body('List the numbers from one to thirty in English.'), temperature=0, max_tokens=32)
    call(CHAT, probe, 401)
    call(CHAT, body([image, image, text]), 400)
    call(CHAT, body([dict(type='image_url', image_url=dict(url='data:image/png;base64,AAAA')), text]), 400)
    call(CHAT, dict(body([image, text]), tool_choice='auto'), 400)

    def control():
        response = call(CHAT, probe)
        return response['choices'][0]['message'], response['usage']

    baseline = control()
    require(baseline[1]['completion_tokens'] == 32, 'short control')
    for _ in range(3):
        require(control() == baseline, 'control drift')
    counts = {}
    for name, question in QUESTIONS.items():
        part = dict(type='text', text=question)
        request = body([image, part])
        count = call('/tokenize', request)['count']
        counts[name] = count
        require(count > 512, 'missing placeholders')
        result = call(CHAT, dict(request, **greedy))
        answer = result['choices'][0]['message']['content']
        print(name, repr(answer), flush=True)
        require(answer.strip() == EXPECTED[name] and result['choices'][0]['finish_reason'] == 'stop'
                and result['usage']['prompt_tokens'] == count, 'OpenAI mismatch')
        other = body([source, part])
        require(call(MESSAGES + '/count_tokens', other)['input_tokens'] == count, 'count mismatch')
        message = call(MESSAGES, dict(other, **greedy))
        require(message['content'] == [dict(type='text', text=answer)]
                and message['usage']['input_tokens'] == count
                and message['stop_reason'] == 'end_turn', 'Messages mismatch')
        stream = call(CHAT, dict(request, stream=True, stream_options=dict(include_usage=True), **greedy))
        require(stream == (answer, count), 'SSE mismatch')
    # Compare identical transitions, reversing the order on the second pair.
    for disconnect in (False, True, True, False):
        print('disconnect', disconnect, flush=True)
        request = dict(body([image, text]), stream=True, stream_options=dict(include_usage=True), **greedy)
        result = call(CHAT, request, disconnect=disconnect)
        if not disconnect:
            require(result == (EXPECTED['name'], counts['name']), 'image replay mismatch')
        for _ in range(3):
            require(control() == baseline, 'text changed after images')


def check_log(path):
    with path.open() as log:
        records = [json.loads(line) for line in log if line.startswith('{')]
    done = [r for r in records if r.get('event') == 'finished']
    require(len(done) == 29 and all(r['cleanup_complete'] for r in done), 'incomplete retirement')
    for row, tokens in zip(done[4:13], [8]*6 + [10]*3):
        require(row['outcome'] == 'completed' and row['output_tokens'] == tokens, 'S-V3 length')
    for index, expected in zip((13, 17, 21, 25), ('completed', 'cancelled', 'cancelled', 'completed')):
        require(done[index]['outcome'] == expected, 'stream disposition')
        require(all(r['output_tokens'] == 32 for r in done[index+1:index+4]), 'control length')


def main(server, provider, model, directory, *, exercise=compare, validate=check_log,
         monitor=None):
    key = secrets.token_hex(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('INKLEBERRY_', 'NOTIFY_SOCKET'))}
    env.update(INKLEBERRY_API_KEY=key, INKLEBERRY_SERVE_CONTEXT_TOKENS='8704',
               INKLEBERRY_WEIGHTS_SHA256='9d2a42b715975f6b595c0b9480f9648f571560fab1212a79e3589209f37a1d0b',
               INKLEBERRY_TOKENIZER_SHA256='7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6')
    out = Path(directory)
    with (out / 'server.log').open('x') as log:
        proc = subprocess.Popen([server, model, provider, '0', 'small-vision'], env=env,
                                stdout=subprocess.PIPE, stderr=log)
        try:
            with monitor(proc) if monitor else nullcontext():
                require(select.select([proc.stdout], [], [], 600)[0], 'startup timeout')
                line = proc.stdout.readline()
                require(line, 'startup failed, inspect server.log')
                exercise(json.loads(line)['port'], key)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=150)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            proc.stdout.close()
        require(proc.returncode == 0, 'shutdown failed')
    validate(out / 'server.log')
    (out / 'complete').touch(exist_ok=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
