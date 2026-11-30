#!/usr/bin/env python3
"""Qualification-only loopback HTTP relay for SSH hosts that prohibit forwarding.

Carries unchanged JSON and SSE bytes. No API adaptation, tool execution or
production deployment. Closing the local client closes the upstream request.
"""
import argparse
import hmac
import http.client
import http.server
import json
from pathlib import Path
import select
import shlex
import subprocess
import threading
import socket
import signal
import sys

PATHS = ('/v1/chat/completions', '/health/ready', '/metrics', '/v1/models')


def request_identity(value):
    if value is None:
        return None
    if (not isinstance(value, str) or not 1 <= len(value) <= 80 or not value.isascii() or
            any(not (c.isalnum() or c in '-_.') for c in value)):
        raise ValueError('Invalid upstream request identity')
    return value


def remote(a):
    request = json.loads(sys.stdin.buffer.readline(1024 * 1024))
    if request['path'] not in PATHS or request['method'] not in ('GET', 'POST'):
        raise ValueError('Unsupported qualification request')
    key = a.key_file.read_text().strip()
    c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=120)
    done = threading.Event()
    connection = []
    stopping = threading.Event()
    errors = []

    def forward():
        try:
            c.request(request['method'], request['path'],
                      None if request['body'] is None else request['body'].encode('utf-8'),
                      {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            connection.append(c.sock)
            response = c.getresponse()
            print(json.dumps(dict(status=response.status, content_type=response.getheader('Content-Type'),
                                  request_id=request_identity(response.getheader('X-Request-ID')))), flush=True)
            while True:
                data = response.read1(4096)
                if not data:
                    break
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
        except (OSError, http.client.HTTPException) as error:
            if not stopping.is_set():
                errors.append(error)
        finally:
            done.set()

    worker = threading.Thread(target=forward, daemon=True)
    worker.start()
    try:
        while not done.is_set():
            if select.select([sys.stdin.buffer], [], [], .05)[0]:
                break  # EOF from controller: close the actual native connection.
    finally:
        stopping.set()
        if connection and connection[0]:
            try:
                connection[0].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        worker.join(timeout=5)
        c.close()
        if worker.is_alive():
            raise RuntimeError("Upstream relay did not stop after cancellation")
        if errors:
            raise errors[0]


def local(a):
    key = a.key_file.read_text().strip()
    if not a.ssh_host or a.ssh_host.startswith('-'):
        raise ValueError('Invalid SSH alias')
    command = ['ssh', '-T', '-o', 'BatchMode=yes', a.ssh_host, shlex.join([
        'python3', a.remote_helper, 'remote', '--port', str(a.remote_port),
        '--key-file', a.remote_key_file])]
    children = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def do_GET(self):
            self.relay('GET')

        def do_POST(self):
            self.relay('POST')

        def relay(self, method):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + key):
                self.send_error(401)
                return
            if self.path not in PATHS or self.headers.get('Transfer-Encoding'):
                self.send_error(400)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 <= size <= 65536:
                    raise ValueError('Request too large')
                body = self.rfile.read(size).decode('utf-8') if method == 'POST' else None
            except (ValueError, UnicodeError):
                self.send_error(400)
                return
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            children.add(child)
            try:
                child.stdin.write((json.dumps(dict(method=method, path=self.path, body=body))+'\n').encode())
                child.stdin.flush()
                # Prefill/tool framing can delay response headers. Observe client EOF
                # while waiting, otherwise an early abort would leave GPU work running.
                while True:
                    ready, _, _ = select.select([child.stdout, self.connection], [], [], .05)
                    if self.connection in ready:
                        return
                    if child.stdout in ready:
                        break
                line = child.stdout.readline(4096)
                if not line:
                    self.send_error(502)
                    return
                header = json.loads(line)
                self.send_response(header['status'])
                self.send_header('Content-Type', header['content_type'])
                identity = request_identity(header.get('request_id'))
                if identity is not None:
                    self.send_header('X-Request-ID', identity)
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                while True:
                    ready, _, _ = select.select([child.stdout, self.connection], [], [], .05)
                    if self.connection in ready:
                        break
                    if child.stdout not in ready:
                        continue
                    data = child.stdout.read1(4096)
                    if not data:
                        break
                    self.wfile.write(data)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                child.stdout.close()
                children.discard(child)

    server = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print(json.dumps(dict(port=server.server_port)), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        for child in list(children):
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['local', 'remote'])
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--key-file', type=Path, required=True)
    p.add_argument('--ssh-host')
    p.add_argument('--remote-helper')
    p.add_argument('--remote-port', type=int)
    p.add_argument('--remote-key-file')
    a = p.parse_args()
    if not 1 <= a.port <= 65535 or not a.key_file.read_text().strip():
        p.error('Invalid port or empty qualification key')
    if a.mode == 'local' and not all((a.ssh_host, a.remote_helper, a.remote_port, a.remote_key_file)):
        p.error('Local mode requires all SSH/remote arguments')
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        (remote if a.mode == 'remote' else local)(a)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
