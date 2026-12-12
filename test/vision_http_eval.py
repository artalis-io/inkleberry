#!/usr/bin/env python3
"""Regression tests for the client-independent exact-answer grader."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualify_vision_http import load_suite, score_suite, score_with_text_probe


class Suite(unittest.TestCase):
    def manifest(self, root):
        data = b'fixture bytes'
        (root / 'shot.png').write_bytes(data)
        case = dict(id='obscured', category='abstention', question='What is the unreadable value?',
                    answer='UNKNOWN',
                    images=[dict(file='shot.png', sha256=hashlib.sha256(data).hexdigest())])
        manifest = root / 'suite.json'
        manifest.write_text(json.dumps(dict(format_version=1, cases=[case])))
        return manifest

    def request(self, answer, finish='stop', usage=12):
        def send(path, payload):
            if path == '/tokenize':
                self.assertNotIn('max_tokens', payload)
                self.assertNotIn('temperature', payload)
                return 200, json.dumps(dict(count=12)), 0
            self.assertEqual(payload['temperature'], 0)
            self.assertTrue(payload['messages'][0]['content'][0]['image_url']['url'].startswith(
                'data:image/png;base64,'))
            response = dict(choices=[dict(message=dict(content=answer), finish_reason=finish)],
                            usage=dict(prompt_tokens=usage))
            return 200, json.dumps(response), 0.1
        return send

    def test_exact_abstention_and_failure_dispositions(self):
        with tempfile.TemporaryDirectory() as path:
            cases = load_suite(self.manifest(Path(path)))
            self.assertTrue(score_suite(cases, self.request('unknown.'), 512)[0]['passed'])
            for request, error in [
                (self.request('I think it is unknown'), 'wrong_answer'),
                (self.request('UNKNOWN', finish='length'), 'output_limit'),
                (self.request('UNKNOWN', usage=13), 'usage_mismatch'),
                (self.request(42), 'invalid_or_unavailable_response'),
            ]:
                result = score_suite(cases, request, 512)[0]
                self.assertFalse(result['passed'])
                self.assertEqual(result['error'], error)

    def test_concurrent_text_probe_and_answer_failure(self):
        for answer in ('4', '5'):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as path:
                running = threading.Event()
                released = threading.Event()
                send = self.request('UNKNOWN')

                def vision(endpoint, payload=None):
                    if endpoint == '/metrics':
                        return 200, f'ifn_serving_active_jobs {int(running.is_set())}\n'.encode(), 0
                    if endpoint == '/v1/chat/completions':
                        running.set()
                        self.assertTrue(released.wait(2))
                    return send(endpoint, payload)

                def peer(endpoint, payload):
                    if running.is_set():
                        self.assertFalse(released.is_set())
                        released.set()
                    content = answer if running.is_set() else '4'
                    response = dict(choices=[dict(message=dict(content=content), finish_reason='stop')])
                    return 200, json.dumps(response), 0.125

                cases = load_suite(self.manifest(Path(path)))
                rows, baseline = score_with_text_probe(cases, vision, peer, 512)
                self.assertEqual(baseline, 0.125)
                self.assertTrue(rows[0]['passed'])
                probe = rows[0]['concurrent_text']
                self.assertTrue(probe['observed_overlap'])
                self.assertEqual('text_seconds' in probe, answer == '4')
                self.assertEqual('error' in probe, answer != '4')

    def test_busy_vision_listener_never_receives_an_image(self):
        def vision(endpoint, payload=None):
            if endpoint == '/metrics':
                return 200, b'ifn_serving_active_jobs 1\n', 0
            self.assertEqual(endpoint, '/tokenize')
            return 200, b'{"count":12}', 0

        def peer(endpoint, payload):
            return 200, b'{"choices":[{"message":{"content":"4"},"finish_reason":"stop"}]}', 0.1

        with tempfile.TemporaryDirectory() as path:
            cases = load_suite(self.manifest(Path(path)))
            rows, _ = score_with_text_probe(cases, vision, peer, 512)
        self.assertFalse(rows[0]['passed'])
        self.assertFalse(rows[0]['concurrent_text']['observed_overlap'])
        self.assertIn('was not idle', rows[0]['concurrent_text']['error'])

    def test_changed_asset_and_duplicate_id_are_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            manifest = self.manifest(root)
            record = json.loads(manifest.read_text())
            record['cases'].append(record['cases'][0])
            manifest.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'repeated'):
                load_suite(manifest)
            self.manifest(root)
            (root / 'shot.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_suite(manifest)


if __name__ == '__main__':
    unittest.main()
