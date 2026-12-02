#!/usr/bin/env python3
"""Qualification containment and real relay EOF/UTF-8 regression tests; no GPU/Pi."""
import http.server
import http.client
import importlib.util
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
spec = importlib.util.spec_from_file_location('qualify_pi', ROOT/'tools/qualify_pi.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Qualification(unittest.TestCase):
    def test_relay_request_identity_rejects_header_injection(self):
        spec=importlib.util.spec_from_file_location('relay',ROOT/'tools/pi/ssh_relay.py')
        relay=importlib.util.module_from_spec(spec);spec.loader.exec_module(relay)
        self.assertEqual(relay.request_identity('req-test-1'),'req-test-1')
        self.assertIsNone(relay.request_identity(None))
        for value in ['', 'x'*81, 'bad\r\nAuthorization: secret', 'árvíz', 123]:
            with self.subTest(value=value),self.assertRaises(ValueError):relay.request_identity(value)

    def test_recovery_policy_refuses_non_reliability_suites(self):
        for suite in ('smoke','long-context'):
            result=subprocess.run([sys.executable,str(ROOT/'tools/qualify_pi.py'),
                '--suite',suite,'--recovery-policy','correct-once',
                '--base-url','http://127.0.0.1:1234/v1','--key-file','/missing',
                '--client-root','/missing','--output','/missing'],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('--recovery-policy is only supported',result.stderr)

    def test_endpoint_is_local_and_credential_free(self):
        self.assertEqual(module.endpoint('http://127.0.0.1:8080/v1').port, 8080)
        for value in ('https://example.com/v1','http://127.0.0.1/v1','http://user:secret@localhost:80/v1',
                      'http://localhost:80/v1?secret=x','http://localhost:80/v1#secret','http://localhost:80/'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                module.endpoint(value)

    def test_sandbox_denies_personal_files_and_limits_writes(self):
        profile = module.sandbox(Path('/Users/demo/test'), Path('/opt/client'), Path('/opt/node/bin/node'),
                                 Path('/opt/qualification/qualify.mjs'), 1234)
        self.assertIn('(deny file-write*)', profile)
        self.assertIn('(deny network*)', profile)
        self.assertIn('(subpath "/Users")', profile)
        self.assertIn('(remote ip "localhost:1234")', profile)
        self.assertNotIn('(subpath "/Users/demo")', profile)
        self.assertIn('/opt/node/lib/node_modules/npm',profile)

    def relay(self, streaming):
        disconnected = threading.Event()
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                received.append(self.rfile.read(int(self.headers['Content-Length'])))
                body = 'árvíztűrő — 🚚'.encode()
                self.send_response(200)
                if streaming:
                    self.send_header('Transfer-Encoding', 'chunked')
                else:
                    self.send_header('Content-Length', str(len(body)))
                self.send_header('Content-Type', 'text/event-stream' if streaming else 'application/json')
                self.send_header('X-Request-ID', 'req-fixture-1')
                self.end_headers()
                if streaming:
                    self.wfile.write(('%x\r\n'%len(body)).encode()+body+b'\r\n')
                    self.wfile.flush()
                    self.connection.settimeout(5)
                    if self.connection.recv(1) == b'':
                        disconnected.set()
                else:
                    self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        child = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                key = Path(folder)/'key';key.write_text('test-only-key')
                child = subprocess.Popen([sys.executable,str(ROOT/'tools/pi/ssh_relay.py'),'remote',
                    '--port',str(server.server_port),'--key-file',str(key)],stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                body = json.dumps(dict(message='árvíztűrő — 🚚'),ensure_ascii=False)
                child.stdin.write((json.dumps(dict(method='POST',path='/v1/chat/completions',body=body))+'\n').encode())
                child.stdin.flush()
                self.assertTrue(select.select([child.stdout],[],[],5)[0])
                metadata=json.loads(child.stdout.readline())
                self.assertEqual(metadata['status'],200)
                self.assertEqual(metadata['request_id'],'req-fixture-1')
                self.assertEqual(child.stdout.read1(4096),'árvíztűrő — 🚚'.encode())
                if streaming:
                    child.stdin.close()
                    self.assertTrue(disconnected.wait(5),'EOF did not close upstream request')
                child.wait(timeout=5)
                self.assertEqual(child.returncode,0,child.stderr.read().decode())
                self.assertEqual(received,[body.encode()])
        finally:
            if child:
                if child.poll() is None:
                    child.kill();child.wait()
                for stream in (child.stdin,child.stdout,child.stderr):
                    if not stream.closed:stream.close()
            server.shutdown();server.server_close();thread.join(timeout=5)

    def test_relay_utf8_and_completion(self):
        self.relay(False)

    def test_relay_cancel_closes_upstream(self):
        self.relay(True)

    def test_local_relay_cancels_before_upstream_headers(self):
        self.local_relay(True)

    def test_local_relay_preserves_safe_request_identity(self):
        self.local_relay(False)

    def local_relay(self, cancel):
        disconnected = threading.Event()
        started = threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                started.set()
                if not cancel:
                    self.send_response(200);self.send_header('Content-Type','application/json')
                    self.send_header('X-Request-ID','req-fixture-2')
                    self.send_header('X-Private-Header','must-not-be-forwarded')
                    self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'{}')
                    return
                self.connection.settimeout(5)
                if self.connection.recv(1) == b'':
                    disconnected.set()

        server = http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        child = client = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder);key=root/'key';key.write_text('test-only-key')
                ssh = root/'ssh'
                ssh.write_text('#!'+sys.executable+'\nimport os,sys,shlex\na=shlex.split(sys.argv[-1]);os.execv(sys.executable,[sys.executable,*a[1:]])\n')
                ssh.chmod(0o755)
                with socket.socket() as reservation:
                    reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
                child=subprocess.Popen([sys.executable,str(ROOT/'tools/pi/ssh_relay.py'),'local',
                    '--port',str(port),'--key-file',str(key),'--ssh-host','fixture',
                    '--remote-helper',str(ROOT/'tools/pi/ssh_relay.py'),
                    '--remote-port',str(server.server_port),'--remote-key-file',str(key)],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,PATH=str(root)+os.pathsep+os.environ.get('PATH','')))
                self.assertTrue(select.select([child.stdout],[],[],5)[0])
                self.assertEqual(json.loads(child.stdout.readline())['port'],port)
                client=socket.create_connection(('127.0.0.1',port),timeout=5)
                client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-only-key\r\nContent-Length: 2\r\n\r\n{}')
                self.assertTrue(started.wait(5))
                if cancel:
                    client.close();client=None
                    self.assertTrue(disconnected.wait(5),'early client EOF left upstream work running')
                else:
                    response=http.client.HTTPResponse(client);response.begin()
                    self.assertEqual(response.status,200)
                    self.assertEqual(response.getheader('X-Request-ID'),'req-fixture-2')
                    self.assertIsNone(response.getheader('X-Private-Header'))
                    self.assertEqual(response.read(),b'{}');response.close();client.close();client=None
                child.terminate();child.wait(timeout=10)
        finally:
            if client:client.close()
            if child:
                if child.poll() is None:child.kill();child.wait()
                child.stdout.close();child.stderr.close()
            server.shutdown();server.server_close();thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
