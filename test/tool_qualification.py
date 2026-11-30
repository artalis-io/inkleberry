#!/usr/bin/env python3
"""Exercise the native qualification client's HTTP path without a GPU/model."""
import http.server,json,sys,threading,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_tools
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.headers.get('Authorization')=='Bearer fixture' else 401)
        self.end_headers();self.wfile.write(b'{"status":"ready"}')
    def do_POST(self):
        body=self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200);self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
class Client(unittest.TestCase):
    def test_numeric_acceptance_rejects_substrings_and_negation(self):
        for value in ['514','**514**','The result is 514.']:
            self.assertTrue(qualify_tools.numeric_answer(value,'514'))
        for value in ['1514','5140','not 514','The answer is not 514','maybe 514 or 4']:
            self.assertFalse(qualify_tools.numeric_answer(value,'514'))
    def test_readiness_authenticated_post_and_failure(self):
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever);thread.start()
        try:
            port=server.server_address[1]
            self.assertEqual(json.loads(qualify_tools.request_http(port,'fixture',path='/health/ready')),dict(status='ready'))
            value=dict(messages=[dict(role='user',content='á 🚚')])
            self.assertEqual(json.loads(qualify_tools.request_http(port,'fixture',value)),value)
            with self.assertRaises(RuntimeError):qualify_tools.request_http(port,'wrong',path='/health/ready')
        finally:server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main()
