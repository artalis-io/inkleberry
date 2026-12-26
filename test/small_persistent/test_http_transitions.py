# SPDX-License-Identifier: Apache-2.0
"""Check phase boundaries and evidence rejection without CUDA or model files."""
import json
import unittest

from http_transitions import ORDER, analyze


def fixture():
    lines = []
    for i in range(2 + 3*len(ORDER)):
        n, m = (540, 8) if i >= 2 and (i-2) % 3 == 0 else (25, 32)
        lines.append(f'sv5 {n} 100 2 512 5')
        lines.extend(f'sv5 1 4 1 256 {token}' for token in range(1, m))
        lines.append(json.dumps(dict(event='finished', input_tokens=n, output_tokens=m,
                                     cleanup_complete=True, outcome='output_limit',
                                     first_output_ns=110, queue_ns=2, run_ns=250)))
    return lines


class Transitions(unittest.TestCase):
    def test_prefill_includes_first_selection(self):
        rows = analyze(fixture(), True)
        self.assertEqual(len([s for s in rows if s['label'] == 'first']), 12)
        self.assertEqual(rows[2]['decode_ns'], 28)
        self.assertEqual(rows[3]['prefill_ns'], 100)
        self.assertEqual(rows[3]['prefill_uploads'], 2)
        self.assertEqual(rows[3]['decode_ns'], 124)
        self.assertEqual(rows[3]['decode_bytes'], 31*256)

    def test_incomplete_or_inconsistent(self):
        lines = fixture()
        for bad in (lines[1:], lines[:-1], lines + lines[:1],
                    [lines[0].replace('25 ', '24 ')] + lines[1:],
                    lines[:1] + ['sv5 1 4 1 256 99'] + lines[2:],
                    lines[:-1] + [lines[-1].replace('true', 'false')]):
            with self.assertRaises(ValueError):
                analyze(bad, True)
