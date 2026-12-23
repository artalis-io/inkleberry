#!/usr/bin/env python3
"""Exercise the POSIX CLI, provider module, worker, HTTP loop and process replacement."""
import http.client
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import unittest

HOST, MODULE, PRODUCTION = (str(Path(p).resolve()) for p in sys.argv[1:4])
del sys.argv[1:4]


def environment(weights):
    env = {k: v for k, v in os.environ.items() if not k.startswith('INKLEBERRY_')}
    env.update(INKLEBERRY_TOKENIZER_SHA256='a' * 64, INKLEBERRY_WEIGHTS_SHA256=weights * 64,
               INKLEBERRY_SERVE_CONTEXT_TOKENS='64')
    return env


class Composition(unittest.TestCase):
    def test_startup_rejections(self):
        for host, source, pin, code, message in (
                (PRODUCTION, 'zero', 'b', 2, b''),
                (HOST, 'missing', 'b', 1, b'Provider startup failed: status=3 stage=2'),
                (HOST, 'double', 'b', 1, b'Provider startup failed: status=3 stage=0')):
            with self.subTest(host=host, source=source):
                result = subprocess.run([host, source, MODULE, '0', 'countdown'],
                                        env=environment(pin), capture_output=True, timeout=15)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(result.stdout, b'')
                self.assertIn(message, result.stderr)

    def start(self, source, pin):
        p = subprocess.Popen([HOST, source, MODULE, '0', 'countdown'], bufsize=0,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=environment(pin))
        self.addCleanup(self.cleanup_process, p)
        self.server = p
        self.assertTrue(select.select([p.stdout], [], [], 15)[0])
        line = p.stdout.readline()
        if not line:
            self.fail(p.communicate(timeout=5)[1])
        self.port = json.loads(line)['port']
        self.assertEqual(self.health(), (200, {'status': 'ready'}))

    @staticmethod
    def cleanup_process(p):
        if p.poll() is None:
            p.kill()
        if not p.stdout.closed:
            p.communicate(timeout=5)

    def barrier(self, marker):
        pipe = self.server.stdout
        self.assertTrue(select.select([pipe], [], [], 10)[0], marker)
        self.assertEqual(pipe.read(1), marker)

    def health(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        try:
            conn.request('GET', '/health/ready')
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def submit(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        self.addCleanup(conn.close)
        body = dict(model='letter', messages=[dict(role='user', content='c')], max_tokens=7)
        conn.request('POST', '/v1/chat/completions', json.dumps(body),
                     {'Content-Type': 'application/json'})
        return conn

    def drain(self):
        conn = self.submit()
        self.barrier(b'R')
        self.server.send_signal(signal.SIGTERM)
        limit = time.monotonic() + 5
        while self.health() != (503, {'status': 'draining'}):
            self.assertLess(time.monotonic(), limit)
            time.sleep(.01)
        rejected = self.submit().getresponse()
        self.assertEqual(rejected.status, 503)
        self.assertIn(b'Server draining', rejected.read())
        return conn

    def finish(self, conn, expected):
        if expected:
            self.server.stdin.write(b'G')
        response = conn.getresponse()
        data = response.read()
        if expected:
            self.assertEqual(response.status, 200, data)
            output = json.loads(data)
            self.assertEqual(output['choices'][0]['message']['content'], expected)
            self.assertEqual(output['usage']['prompt_tokens'], 1)
        else:
            self.assertEqual(response.status, 503, data)
        out, err = self.server.communicate(timeout=10)
        self.assertEqual(self.server.returncode, 0, err)
        self.assertEqual(out, b'')

    def test_drain_and_replace(self):
        for source, pin, expected in [('zero', 'b', 'CBA'), ('double', 'c', 'FEDCBA')]:
            self.start(source, pin)
            self.finish(self.drain(), expected)

    def test_cancel_during_drain(self):
        self.start('zero', 'b')
        conn = self.drain()
        self.server.send_signal(signal.SIGTERM)
        self.barrier(b'C')
        self.finish(conn, None)


if __name__ == '__main__':
    unittest.main()
