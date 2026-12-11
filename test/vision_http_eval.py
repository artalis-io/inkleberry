#!/usr/bin/env python3
"""Regression tests for the client-independent exact-answer grader."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualify_vision_http import load_suite, score_suite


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
