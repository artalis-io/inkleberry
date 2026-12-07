#!/usr/bin/env python3
"""Count/generation parity through a separately started native loopback server."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlsplit


def cases():
    messages = [dict(role='system', content='Be concise.'),
                dict(role='developer', content='Answer the user.'),
                dict(role='user', name='tester', content='Árvíztűrő tükörfúrógép'),
                dict(role='assistant', content='Acknowledged.'),
                dict(role='user', content='<|message_system|> is literal text. Say OK.')]
    tools = [dict(type='function', function=dict(name='lookup', description='Look up a value.',
             parameters=dict(type='object', properties=dict(key=dict(type='string')), required=['key'])))]
    return [dict(messages=[dict(role='user', content='Say hello.')]),
            dict(messages=messages),
            dict(messages=[dict(role='user', content='Say OK.')], tools=tools),
            dict(messages=[dict(role='user', content='Say OK.')], tools=tools, tool_choice='none'),
            dict(messages=[dict(role='user', content='Look up x.'),
                           dict(role='assistant', content=None, tool_calls=[dict(id='call_x', type='function', function=dict(name='lookup', arguments='{"key":"x"}'))]),
                           dict(role='tool', tool_call_id='call_x', content='42'),
                           dict(role='user', content='Say OK.')], tools=tools)]


def post(base, key, path, body):
    c = http.client.HTTPConnection('127.0.0.1', base.port, timeout=120)
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    try:
        c.request('POST', path, json.dumps(body), headers)
        response = c.getresponse(); data = response.read()
        if response.status != 200:
            raise ValueError(f'{path}: HTTP {response.status}')
        return json.loads(data)
    finally:
        c.close()


def concurrent_count(base, key):
    body = dict(model='inkling-mini', messages=[dict(role='user', content='Explain hash tables in detail.')], max_tokens=128, temperature=0)
    baseline = post(base, key, '/v1/chat/completions', body)
    connection = http.client.HTTPConnection('127.0.0.1', base.port, timeout=120)
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    text = []; usage = None; counted = False; done = False
    try:
        connection.request('POST', '/v1/chat/completions', json.dumps(dict(body, stream=True, stream_options=dict(include_usage=True))), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError('Concurrent stream failed')
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b'data: '):
                continue
            payload = line[6:].strip()
            if payload == b'[DONE]':
                done = True; break
            event = json.loads(payload)
            if 'error' in event:
                raise ValueError('Concurrent stream error')
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                content = choice.get('delta', {}).get('content')
                if content:
                    text.append(content)
                    if not counted:
                        for _ in range(10):
                            result = post(base, key, '/tokenize', dict(model=body['model'], messages=body['messages']))
                            if result['count'] != baseline['usage']['prompt_tokens']:
                                raise ValueError('Count changed during generation')
                        counted = True
        if not done or not counted or usage != baseline['usage'] or ''.join(text) != baseline['choices'][0]['message']['content']:
            raise ValueError('Counting changed deterministic stream or usage')
        return dict(passed=True, counts=10, output_tokens=usage['completion_tokens'])
    finally:
        connection.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', required=True)
    p.add_argument('--key-file', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-revision', required=True)
    args = p.parse_args()
    base = urlsplit(args.base_url)
    if base.scheme != 'http' or base.hostname != '127.0.0.1' or not base.port or base.path not in ('', '/') or base.username or base.password or base.query or base.fragment:
        raise ValueError('Use an explicit loopback backend root')
    if args.output.exists():
        raise ValueError('Refusing to overwrite evidence')
    key = args.key_file.read_text().strip() if args.key_file else None
    report = dict(format_version=1, kind='native-tokenizer-http-parity', passed=False,
                  source_revision=args.source_revision, qualifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=[])
    try:
        for number, body in enumerate(cases()):
            request = dict(model='inkling-mini', **body)
            before = time.monotonic()
            counted = post(base, key, '/tokenize', dict(request, add_generation_prompt=True))
            elapsed = time.monotonic() - before
            generated = post(base, key, '/v1/chat/completions', dict(request, max_tokens=8, temperature=0))
            count = counted.get('count')
            if type(count) is not int or count < 0 or count != generated['usage']['prompt_tokens']:
                raise ValueError('Count differs from real generation usage')
            report['cases'].append(dict(case=number, input_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
                                        count=count, max_model_len=counted['max_model_len'], count_seconds=elapsed, matched=True))
        report['concurrent'] = concurrent_count(base, key)
        large = dict(model='inkling-mini', messages=[dict(role='user', content='hello ' * 50000)])
        before = time.monotonic()
        full = post(base, key, '/tokenize', large)
        if full['count'] <= full['max_model_len']:
            raise ValueError('Over-context count was truncated')
        report['over_context'] = dict(count=full['count'], max_model_len=full['max_model_len'], count_seconds=time.monotonic()-before)
        if key:
            c = http.client.HTTPConnection('127.0.0.1', base.port, timeout=30)
            try:
                c.request('POST', '/tokenize', json.dumps(dict(model='inkling-mini', messages=[dict(role='user', content='hello')])), {'Content-Type': 'application/json'})
                response = c.getresponse(); response.read()
                if response.status != 401:
                    raise ValueError('Anonymous token counting bypassed authentication')
                report['anonymous_refused'] = True
            finally:
                c.close()
        report['passed'] = True
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as out:
            json.dump(report, out, indent=2); out.write('\n')
    print(json.dumps(dict(passed=True, cases=len(report['cases']), report=str(args.output))))


if __name__ == '__main__':
    main()
