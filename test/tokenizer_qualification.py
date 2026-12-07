#!/usr/bin/env python3
"""Exercise the parity grader with a CPU protocol double, including refusal."""
import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Qualification(unittest.TestCase):
    def run_case(self, mismatch):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                document = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.headers.get('Authorization') != 'Bearer fixture':
                    self.send_response(401); self.end_headers(); return
                tokens = len(json.dumps(document['messages']))
                usage = dict(prompt_tokens=tokens + mismatch, completion_tokens=1, total_tokens=tokens + mismatch + 1)
                body = dict(count=tokens, max_model_len=8192) if self.path == '/tokenize' else dict(usage=usage, choices=[dict(message=dict(content='hello'))])
                if document.get('stream'):
                    wire = b'data: '+json.dumps(dict(choices=[dict(delta=dict(content='hello'))])).encode()+b'\n\ndata: '+json.dumps(dict(choices=[],usage=usage)).encode()+b'\n\ndata: [DONE]\n\n'
                else:
                    wire = json.dumps(body).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(wire))); self.end_headers(); self.wfile.write(wire)
        with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory() as folder:
            thread = threading.Thread(target=server.serve_forever); thread.start()
            try:
                root = Path(folder); (root/'key').write_text('fixture')
                result = subprocess.run([sys.executable, str(ROOT/'tools/qualify_tokenizer.py'), '--base-url', f'http://127.0.0.1:{server.server_port}', '--key-file', str(root/'key'), '--source-revision', 'cpu-grader-fixture', '--output', str(root/'receipt.json')], capture_output=True, text=True, timeout=15)
                report = json.loads((root/'receipt.json').read_text())
                self.assertEqual(report['passed'], not mismatch)
                self.assertEqual(result.returncode == 0, not mismatch)
                if not mismatch:
                    self.assertEqual(len(report['cases']), 5)
                    self.assertTrue(report['anonymous_refused'])
                    self.assertGreater(report['over_context']['count'], 8192)
            finally:
                server.shutdown(); thread.join(timeout=5)

    def test_equal_usage(self): self.run_case(0)
    def test_wrong_usage_rejected(self): self.run_case(1)


if __name__ == '__main__':
    unittest.main()
