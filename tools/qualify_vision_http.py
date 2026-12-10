#!/usr/bin/env python3
"""Read-only HTTP image qualification against external synthetic reference assets.

Does not start/stop services or acquire a GPU. The operator owns isolation,
packaged server launch, reservation and restoration. Never logs the API key.
"""
import argparse
import base64
import hashlib
import http.client
import json
from pathlib import Path
import socket
import time
from urllib.parse import urlsplit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--key-file', type=Path, required=True)
    p.add_argument('--png', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    u = urlsplit(a.url)
    if u.scheme != 'http' or u.hostname not in ('127.0.0.1', '::1') or u.username or u.password:
        p.error('Use an isolated explicit loopback HTTP endpoint')
    key = a.key_file.read_text().strip()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    image = 'data:image/png;base64,' + base64.b64encode(a.png.read_bytes()).decode()
    record = dict(format_version=1, png_sha256=hashlib.sha256(a.png.read_bytes()).hexdigest(),
                  tasks=[], checks={})

    def request(path, value=None, auth=True):
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=180)
        h = dict(headers)
        if not auth: h.pop('Authorization')
        start = time.monotonic()
        c.request('GET' if value is None else 'POST', path,
                  None if value is None else json.dumps(value).encode(), h)
        r = c.getresponse(); body = r.read(); status = r.status
        c.close()
        return status, body, time.monotonic() - start

    def text():
        status, body, _ = request('/v1/chat/completions', dict(model='inkling-mini',
            messages=[dict(role='user', content='What is 2 + 2? Answer briefly.')],
            temperature=0, max_tokens=256))
        assert status == 200, (status, body[:300])
        result = json.loads(body)
        return result['choices'][0]['message'], result['usage']

    assert request('/health/ready')[0] == 200
    baseline = text()
    prompts = json.loads(a.prompts.read_text())
    for task in prompts['tasks']:
        messages = [dict(role='user', content=[dict(type='image_url', image_url=dict(url=image)),
                                               dict(type='text', text=task['question'])])]
        count_status, count_body, _ = request('/tokenize', dict(model='inkling-mini', messages=messages))
        assert count_status == 200, count_body[:300]
        count = json.loads(count_body)['count']
        assert count == task['prompt_tokens'], (task['name'], count)
        value = dict(model='inkling-mini', messages=messages, temperature=0, max_tokens=512)
        assert request('/v1/chat/completions', value, auth=False)[0] == 401
        status, body, elapsed = request('/v1/chat/completions', value)
        assert status == 200, (status, body[:500])
        response = json.loads(body); content = response['choices'][0]['message']['content']
        assert response['choices'][0]['finish_reason'] == 'stop', response
        assert all(word in content.lower() for word in task['expected']), content
        assert response['usage']['prompt_tokens'] == count
        streamed = dict(value, stream=True, stream_options=dict(include_usage=True))
        assert request('/v1/chat/completions', streamed, auth=False)[0] == 401
        status, body, stream_elapsed = request('/v1/chat/completions', streamed)
        assert status == 200 and b'data: [DONE]' in body, body[:500]
        events = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith(b'data: ') and line != b'data: [DONE]']
        combined = ''.join(choice['delta'].get('content', '') for event in events
                           for choice in event.get('choices', []))
        assert combined == content, (combined, content)
        usage = next(event['usage'] for event in events if event.get('usage'))
        assert usage == response['usage'], (usage, response['usage'])
        record['tasks'].append(dict(name=task['name'], content=content,
                                    usage=usage, json_seconds=elapsed, sse_seconds=stream_elapsed))
        assert text() == baseline, 'Text recovery differs after image'

    # Disconnect an actual image generation, then require queued text recovery.
    value = streamed
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=180)
    c.request('POST', '/v1/chat/completions', json.dumps(value).encode(), headers)
    r = c.getresponse(); assert r.status == 200
    assert r.readline().startswith(b'data:')
    # Force socket teardown rather than waiting for the SSE body.
    if c.sock: c.sock.shutdown(socket.SHUT_RDWR)
    c.close(); r.close()
    assert text() == baseline, 'Text recovery differs after disconnect'
    assert request('/health/ready')[0] == 200
    record['checks'] = dict(count_usage=True, json_sse_equivalent=True,
                           authentication=True, text_recovery=True, disconnect_recovery=True)
    a.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(tasks=len(record['tasks']), checks=record['checks'])))


if __name__ == '__main__':
    main()
