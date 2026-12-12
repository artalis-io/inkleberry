#!/usr/bin/env python3
"""Read-only HTTP image qualification against external synthetic reference assets.

Does not start/stop services or acquire a GPU. The operator owns isolation,
packaged server launch, reservation and restoration. Never logs the API key.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import re
import socket
import time
from urllib.parse import urlsplit


MAX_URL_BYTES = 4 * 1024 * 1024
MAX_BODY_BYTES = 5 * 1024 * 1024


def exact_answer(text):
    """Allow case, whitespace and trailing sentence punctuation only."""
    return re.sub(r'\s+', ' ', text.strip()).rstrip('.!?').casefold()


def load_suite(path):
    source = json.loads(path.read_text())
    if source.get('format_version') != 1 or not source.get('cases'):
        raise ValueError('Expected a nonempty version-1 vision suite')
    root = path.resolve().parent
    cases = []
    names = set()
    for row in source['cases']:
        name, category = row['id'], row['category']
        question, answer = row['question'], row['answer']
        if (not all(isinstance(value, str) and value.strip()
                    for value in (name, category, question, answer)) or name in names):
            raise ValueError('Invalid or repeated vision case')
        names.add(name)
        assets = []
        if not isinstance(row['images'], list) or not 1 <= len(row['images']) <= 2:
            raise ValueError(f'{name}: expected one or two inline images')
        for image in row['images']:
            file = (root / image['file']).resolve()
            mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}.get(file.suffix.lower())
            if not file.is_relative_to(root) or not file.is_file() or not mime:
                raise ValueError(f'{name}: invalid image path')
            with file.open('rb') as stream:
                raw = stream.read(MAX_URL_BYTES)
            digest = hashlib.sha256(raw).hexdigest()
            if digest != image['sha256']:
                raise ValueError(f'{name}: image checksum changed')
            url = f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')
            if len(url) > MAX_URL_BYTES:
                raise ValueError(f'{name}: image exceeds inline byte limit')
            assets.append((url, digest))
        cases.append((name, category, question, answer, assets))
    return cases


def score_suite(cases, request, max_tokens):
    results = []
    for name, category, question, expected, assets in cases:
        parts = []
        for i, (url, _) in enumerate(assets):
            if len(assets) == 2:
                parts.append(dict(type='text', text=f'Image {"AB"[i]}:'))
            parts.append(dict(type='image_url', image_url=dict(url=url)))
        parts.append(dict(type='text', text=question))
        count_input = dict(model='inkling-mini', messages=[dict(role='user', content=parts)])
        payload = dict(count_input, temperature=0, max_tokens=max_tokens)
        if len(json.dumps(payload).encode()) > MAX_BODY_BYTES:
            raise ValueError(f'{name}: request exceeds body byte limit')
        result = dict(id=name, category=category, expected=expected,
                      image_sha256=[digest for _, digest in assets], passed=False)
        try:
            status, body, _ = request('/tokenize', count_input)
            if status != 200:
                result.update(error='count_http_error', status=status)
            else:
                count = json.loads(body)['count']
                if type(count) is not int or count < 1:
                    raise ValueError('Invalid prompt count')
                status, body, elapsed = request('/v1/chat/completions', payload)
                result.update(http_status=status, elapsed_seconds=elapsed, counted_tokens=count)
                if status != 200:
                    result['error'] = 'completion_http_error'
                else:
                    response = json.loads(body)
                    choice = response['choices'][0]
                    text = choice['message']['content']
                    if text is None:
                        text = ''
                    if not isinstance(text, str):
                        raise ValueError('Invalid answer content')
                    finish = choice['finish_reason']
                    usage = response['usage']['prompt_tokens']
                    result.update(answer=text, finish=finish, prompt_tokens=usage)
                    if type(usage) is not int or count != usage:
                        result['error'] = 'usage_mismatch'
                    elif finish != 'stop':
                        result['error'] = 'output_limit' if finish == 'length' else 'incomplete'
                    elif exact_answer(text) != exact_answer(expected):
                        result['error'] = 'wrong_answer'
                    else:
                        result['passed'] = True
        except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError, IndexError):
            result['error'] = 'invalid_or_unavailable_response'
        results.append(result)
    return results


def loopback_url(value):
    url = urlsplit(value)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1') or
            url.username or url.password or url.path not in ('', '/') or
            url.query or url.fragment):
        raise ValueError('Use an isolated explicit loopback HTTP endpoint')
    return url


def http_client(url, headers):
    def request(path, value=None, auth=True):
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=180)
        h = dict(headers)
        if not auth:
            h.pop('Authorization')
        start = time.monotonic()
        try:
            conn.request('GET' if value is None else 'POST', path,
                         None if value is None else json.dumps(value).encode(), h)
            response = conn.getresponse()
            return response.status, response.read(), time.monotonic() - start
        finally:
            conn.close()
    return request


class ProbeError(ValueError):
    """A probe failure whose message can safely be written to a report."""


def text_probe(request):
    status, body, elapsed = request('/v1/chat/completions', dict(model='inkling-mini',
        messages=[dict(role='user', content='What is two plus two? Give only the numeral.')],
        temperature=0, max_tokens=128))
    if status != 200:
        raise ProbeError(f'Text probe returned HTTP {status}')
    choice = json.loads(body)['choices'][0]
    if choice['finish_reason'] != 'stop' or exact_answer(choice['message']['content'] or '') != '4':
        raise ProbeError('Text probe did not finish with the expected answer')
    return elapsed


def active_jobs(request):
    status, body, _ = request('/metrics')
    match = re.search(rb'^ifn_serving_active_jobs (\d+)$', body, re.M)
    if status != 200 or not match:
        raise ProbeError('Vision listener did not expose serving activity')
    return int(match[1])


def score_with_text_probe(cases, vision, peer, max_tokens):
    scores = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for case in cases:
            probe = dict(observed_overlap=False)
            def request(path, payload):
                if path == '/tokenize':
                    return vision(path, payload)
                image = None
                try:
                    if active_jobs(vision) != 0:
                        raise ProbeError('Vision listener was not idle before the case')
                    image = pool.submit(vision, path, payload)
                    deadline = time.monotonic() + 10
                    while not image.done() and time.monotonic() < deadline:
                        if active_jobs(vision) == 1 and not image.done():
                            probe['observed_overlap'] = True
                            probe['text_seconds'] = text_probe(peer)
                            break
                        time.sleep(0.02)
                    if not probe['observed_overlap']:
                        raise ProbeError('Image activity was not observed')
                except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
                        AttributeError, IndexError) as error:
                    probe['error'] = str(error) if isinstance(error, ProbeError) else type(error).__name__
                    if image is None:
                        raise
                return image.result()
            row = score_suite([case], request, max_tokens)[0]
            row['concurrent_text'] = probe
            scores.append(row)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--key-file', type=Path, required=True)
    p.add_argument('--png', type=Path)
    p.add_argument('--prompts', type=Path)
    p.add_argument('--suite', type=Path, help='Run a checksum-pinned exact-answer manifest')
    p.add_argument('--max-tokens', type=int, default=512, help='Output limit for suite mode')
    p.add_argument('--probe-text', action='store_true', help='Measure text during each image case')
    p.add_argument('--text-url', help='Separate text listener for an isolation comparison')
    p.add_argument('--text-key-file', type=Path, help='API key for the separate text listener')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not ((a.suite and not a.png and not a.prompts) or
            (not a.suite and a.png and a.prompts)):
        p.error('Provide --suite or both --png and --prompts')
    if not 1 <= a.max_tokens <= 4096:
        p.error('--max-tokens must be between 1 and 4096')
    if a.output.exists():
        p.error('Preserve the previous report; select a new output file')
    if a.probe_text and not a.suite:
        p.error('--probe-text requires --suite')
    if bool(a.text_url) != bool(a.text_key_file) or (a.text_url and not a.probe_text):
        p.error('Use --text-url and --text-key-file together with --probe-text')
    try:
        u = loopback_url(a.url)
        peer_url = loopback_url(a.text_url) if a.text_url else None
        if peer_url and (peer_url.hostname, peer_url.port or 80) == (u.hostname, u.port or 80):
            raise ValueError('Use a distinct listener for --text-url')
    except ValueError as error:
        p.error(str(error))
    key = a.key_file.read_text().strip()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    request = http_client(u, headers)
    peer = request
    if peer_url:
        peer = http_client(peer_url, dict(headers, Authorization='Bearer ' +
                                          a.text_key_file.read_text().strip()))

    def text():
        status, body, _ = request('/v1/chat/completions', dict(model='inkling-mini',
            messages=[dict(role='user', content='What is 2 + 2? Answer briefly.')],
            temperature=0, max_tokens=256))
        if status != 200:
            raise ProbeError(f'Text baseline returned HTTP {status}')
        result = json.loads(body)
        return result['choices'][0]['message'], result['usage']

    if a.suite:
        try:
            cases = load_suite(a.suite)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            p.error(f'Invalid suite: {error}')
        results = []
        idle_seconds = None
        recovery = False
        failure = None
        phase = 'vision_readiness'
        probe_errors = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
                        AttributeError, IndexError)
        try:
            status, _, _ = request('/health/ready')
            if status != 200:
                raise ProbeError(f'Vision listener readiness returned HTTP {status}')
            phase = 'vision_text_baseline'
            baseline = text()
            if a.probe_text:
                phase = 'idle_text_probe'
                idle_seconds = text_probe(peer)
        except probe_errors as error:
            failure = dict(phase=phase, reason=str(error) if isinstance(error, ProbeError)
                           else type(error).__name__)
        else:
            if a.probe_text:
                results = score_with_text_probe(cases, request, peer, a.max_tokens)
            else:
                results = score_suite(cases, request, a.max_tokens)
            try:
                recovery = text() == baseline
            except probe_errors:
                recovery = False
        categories = {}
        for row in results:
            scored = categories.setdefault(row['category'], dict(cases=0, correct=0))
            scored['cases'] += 1
            scored['correct'] += int(row['passed'])
        report = dict(format_version=1, suite_sha256=hashlib.sha256(a.suite.read_bytes()).hexdigest(),
                      max_output_tokens=a.max_tokens, temperature=0, cases=results, categories=categories,
                      text_recovery=recovery,
                      passed=all(row['passed'] for row in results) and recovery)
        if failure:
            report['failure'] = failure
        if a.probe_text:
            probes_ok = bool(results) and all('text_seconds' in row['concurrent_text'] for row in results)
            report['text_probe'] = dict(separate_listener=bool(peer_url), idle_seconds=idle_seconds,
                                        passed=probes_ok)
            report['passed'] = report['passed'] and probes_ok
        with a.output.open('x') as out:
            json.dump(report, out, indent=2)
            out.write('\n')
        print(json.dumps(dict(passed=report['passed'], cases=len(results),
                              correct=sum(row['passed'] for row in results))))
        return 0 if report['passed'] else 1

    assert request('/health/ready')[0] == 200
    baseline = text()
    image = 'data:image/png;base64,' + base64.b64encode(a.png.read_bytes()).decode()
    record = dict(format_version=1, png_sha256=hashlib.sha256(a.png.read_bytes()).hexdigest(),
                  tasks=[], checks={})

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
    raise SystemExit(main())
