#!/usr/bin/env python3
"""Public example contracts: no model/provider/transport-private imports."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ifn_client_example', ROOT/'examples/http/client.py')
client = importlib.util.module_from_spec(spec); spec.loader.exec_module(client)


class Response(io.BytesIO):
    def __init__(self, status, body, headers=None):
        super().__init__(body); self.status = status
        self.headers = headers or {'Content-Type': 'text/event-stream'}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class Client(unittest.TestCase):
    def run_stream(self, responses, consume):
        connections = []
        class Connection:
            def __init__(self, *args, **kwargs):
                self.closed = False; self.response = responses.pop(0); connections.append(self)
            def request(self, *args): pass
            def getresponse(self): return self.response
            def close(self): self.closed = True
        with patch.object(client.http.client, 'HTTPConnection', Connection), patch.object(client.time, 'sleep') as sleep:
            consume(client.Client('http://127.0.0.1:8080', 'key'))
        self.assertTrue(all(c.closed for c in connections))
        return sleep

    def test_explicit_overload_then_normal_completion(self):
        sleep = self.run_stream([Response(429, b'', {'Retry-After': '1'}), Response(200, b'data: {"choices":[]}\n\ndata: [DONE]\n\n')], lambda c: self.assertEqual(list(c.stream([])), [{'choices': []}]))
        sleep.assert_called_once_with(1)

    def test_partial_tool_stream_is_never_replayed(self):
        event = {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{"partial":'}}]}}]}
        response = Response(200, b'data: ' + json.dumps(event).encode() + b'\n\n')
        def consume(c):
            stream = c.stream([])
            self.assertEqual(next(stream), event)
            with self.assertRaisesRegex(RuntimeError, 'Interrupted SSE'):
                next(stream)
        self.run_stream([response], consume)

    def test_cancel_closes_transport(self):
        def consume(c):
            stream = c.stream([]); next(stream); stream.close()
        self.run_stream([Response(200, b'data: {}\n\n')], consume)

    def test_errored_stream_does_not_finish_normally(self):
        def consume(c):
            with self.assertRaisesRegex(RuntimeError, 'Generation failed'):
                list(c.stream([]))
        self.run_stream([Response(200, b'data: {"error":{}}\n\n')], consume)

    def test_oversize_event_fails_boundedly(self):
        def consume(c):
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                list(c.stream([]))
        self.run_stream([Response(200, b'data: ' + b'x'*65536 + b'\n\n')], consume)


if __name__ == '__main__':
    unittest.main()
