#!/usr/bin/env python3
"""Standard-library HTTP/SSE consumer. No runtime, model or transport imports."""
import argparse
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlsplit


class Client:
    def __init__(self, base_url, key=None, timeout=60):
        self.base = urlsplit(base_url)
        if self.base.scheme not in ('http', 'https') or self.base.username or self.base.password:
            raise ValueError('Use an HTTP(S) URL without embedded credentials')
        if self.base.query or self.base.fragment:
            raise ValueError('Base URL cannot contain a query or fragment')
        self.key = key
        self.timeout = timeout

    def request(self, path, document, retries=2):
        """Retry only explicit pre-admission 429/503. Never replay a broken stream."""
        for attempt in range(retries + 1):
            factory = http.client.HTTPSConnection if self.base.scheme == 'https' else http.client.HTTPConnection
            connection = factory(self.base.hostname, self.base.port, timeout=self.timeout)
            headers = {'Content-Type': 'application/json'}
            if self.key:
                headers['Authorization'] = 'Bearer ' + self.key
            try:
                connection.request('POST', self.base.path.rstrip('/') + path,
                                   json.dumps(document).encode(), headers)
                response = connection.getresponse()
                if response.status in (429, 503) and attempt < retries:
                    response.read()
                    retry = response.getheader('Retry-After', '1')
                    delay = min(10, max(0, int(retry))) if retry.isdecimal() else 1
                    connection.close()
                    time.sleep(delay)
                    continue
                if response.status != 200:
                    # Do not log request bodies, credentials or provider error contents.
                    response.read()
                    raise RuntimeError(f'HTTP {response.status}')
                return connection, response
            except BaseException:
                connection.close()
                raise
        raise AssertionError('unreachable')

    def tokenize(self, messages, model='inkling-mini'):
        connection, response = self.request('/tokenize', dict(model=model, messages=messages,
                                                              add_generation_prompt=True))
        try:
            return json.loads(response.read())
        finally:
            connection.close()

    def stream(self, messages, model='inkling-mini', tools=None, max_tokens=512):
        """Close this generator to cancel. Partial tool arguments must not execute.

        Yield complete SSE JSON events; require a normal [DONE] before returning.
        A caller may accumulate tool arguments but must wait for tool_calls finish
        and complete valid JSON before executing any tool.
        """
        document = dict(model=model, messages=messages, stream=True, max_tokens=max_tokens,
                        stream_options={'include_usage': True})
        if tools is not None:
            document['tools'] = tools
        connection, response = self.request('/v1/chat/completions', document)
        try:
            if not response.getheader('Content-Type', '').startswith('text/event-stream'):
                raise RuntimeError('Expected SSE')
            data = []
            while True:
                line = response.readline(65537)
                if len(line) > 65536 or sum(map(len, data)) + len(line) > 65536:
                    raise RuntimeError("SSE event exceeds client budget")
                if not line:
                    raise RuntimeError('Interrupted SSE: discard incomplete assistant/tool turn')
                if line in (b'\n', b'\r\n'):
                    if not data:
                        continue
                    payload = b'\n'.join(data)
                    data = []
                    if payload == b'[DONE]':
                        return
                    event = json.loads(payload)
                    if 'error' in event:
                        raise RuntimeError('Generation failed: discard incomplete turn')
                    yield event
                elif line.startswith(b'data:'):
                    data.append(line[5:].strip())
        finally:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8080')
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--prompt', default='Say hello briefly.')
    parser.add_argument('--cancel-after', type=int, default=0, help='Close after N SSE events')
    options = parser.parse_args()
    key = options.key_file.read_text().strip() if options.key_file else None
    client = Client(options.base_url, key)
    messages = [dict(role='user', content=options.prompt)]
    print('Prompt:', client.tokenize(messages))
    events = client.stream(messages)
    try:
        for number, event in enumerate(events, 1):
            print(json.dumps(event, ensure_ascii=False), flush=True)
            if options.cancel_after and number >= options.cancel_after:
                break
    finally:
        events.close()


if __name__ == '__main__':
    main()
