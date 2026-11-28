"""Bounded local transport to the public-ABI evaluation worker, not a server."""
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time


class Client:
    def __init__(self, worker, model, stderr):
        self.process = subprocess.Popen([str(worker), str(model)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, bufsize=0)
        # Keep the worker inside the outer qualification supervisor's group.
        # This native token worker never spawns subprocesses; local abort owns
        # its direct PID, while hard runner timeouts kill the complete group.
        os.set_blocking(self.process.stdin.fileno(), False)
        self.buffer = b''
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.closed = False
        try:
            self.header = self.read(180)
            if self.header != {'ready': True, 'weight_profile': 'nvfp4-mtp', 'execution_profile': 'fp8-graph'}:
                raise ValueError('Unexpected worker configuration')
        except BaseException:
            self.abort()
            raise

    def read(self, timeout=90):
        deadline = time.monotonic() + timeout
        while b'\n' not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise TimeoutError('Tool worker response timed out')
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError('Tool worker exited unexpectedly')
            self.buffer += data
            if len(self.buffer) > 4 * 1024 * 1024:
                raise ValueError('Tool worker response too large')
        line, self.buffer = self.buffer.split(b'\n', 1)
        return json.loads(line)

    def call(self, frame, timeout=90):
        if self.closed:
            raise ValueError('Worker closed')
        deadline = time.monotonic() + timeout
        remaining = memoryview(frame)
        with selectors.DefaultSelector() as writer:
            writer.register(self.process.stdin, selectors.EVENT_WRITE)
            while remaining:
                available = deadline - time.monotonic()
                if available <= 0 or not writer.select(available):
                    raise TimeoutError('Tool worker input timed out')
                try:
                    sent = os.write(self.process.stdin.fileno(), remaining[:65536])
                except BlockingIOError:
                    continue
                if not sent:
                    raise RuntimeError('Tool worker input closed')
                remaining = remaining[sent:]
        available = deadline - time.monotonic()
        if available <= 0:
            raise TimeoutError('Tool worker response timed out')
        return self.read(available)

    def encode(self, text, special=False):
        data = text.encode('utf-8')
        if len(data) > 131072:
            raise ValueError('Input segment too large')
        row = self.call(f'E {int(special)} {len(data)}\n'.encode() + data + b'\n')
        ids = row.get('ids')
        if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < 200058 for t in ids):
            raise ValueError('Invalid tokenizer response')
        return ids

    def decode(self, ids):
        if not ids:
            return ''
        if len(ids) > 32768 or any(type(t) is not int or not 0 <= t < 200058 for t in ids):
            raise ValueError('Invalid token span')
        row = self.call(f'D {len(ids)}\n'.encode() + (' '.join(map(str, ids)) + '\n').encode())
        return bytes.fromhex(row['hex']).decode('utf-8', errors='strict')

    def generate(self, ids, scope, cancel_after=0):
        if (not ids or len(ids) > 30720 or any(type(t) is not int or not 0 <= t < 200058 for t in ids)
                or not isinstance(scope, bytes) or len(scope) > 64 or type(cancel_after) is not int
                or not -1 <= cancel_after <= 2048):
            raise ValueError('Invalid generation input')
        frame = f'G {len(ids)} {cancel_after} {len(scope)}\n'.encode()
        frame += (' '.join(map(str, ids)) + '\n').encode() + scope + b'\n'
        return self.call(frame)

    def close(self):
        row = self.call(b'Q\n')
        if row != {'closed': True, 'status': 0} or self.process.wait(timeout=15) != 0:
            raise ValueError('Worker failed clean termination')
        self.closed = True
        self.selector.close()
        self.process.stdin.close(); self.process.stdout.close()

    def abort(self):
        if self.process.poll() is None:
            try:
                self.process.terminate()
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=5)
        self.closed = True
        self.selector.close()
        self.process.stdin.close(); self.process.stdout.close()
