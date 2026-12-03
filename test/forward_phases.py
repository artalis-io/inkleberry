#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualify_forward_phases import analyze


def fixture():
    blocks = []
    for block in range(5):
        rows = []
        for case in range(7):
            for run in range(6):
                rows.append(dict(workload_revision='native-serving-v1', profile='ar',
                                 case=case, run=run, warmup=run == 0, prompt_tokens=27,
                                 tokens=[17] * 20, generated=20, finish=1, steps=0,
                                 lookup_steps=0, accepted=0, drafts=0, elapsed_ns=201,
                                 first_token_ns=10, token_times_ns=list(range(10, 201, 10)),
                                 input_sha256='0' * 64, config_sha256='1' * 64))
        blocks.append(rows)
    return blocks


class PhaseEvidence(unittest.TestCase):
    def test_matched(self):
        report = analyze(fixture())
        self.assertTrue(report['passed'])
        self.assertEqual(report['cases'][0]['candidate_repetitions'], 10)

    def test_regression_fails(self):
        blocks = fixture()
        for row in blocks[1]:
            row['elapsed_ns'] *= 2
        self.assertFalse(analyze(blocks)['passed'])

    def test_missing_or_changed_evidence(self):
        for field, value in [('tokens', [18] * 20), ('config_sha256', '2' * 64),
                             ('token_times_ns', []), ('warmup', 'false')]:
            rows = fixture()
            rows[1][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(rows)
        with self.assertRaises(ValueError):
            analyze(fixture()[:-1])

    def test_short_responses_are_ttft_checks(self):
        rows = fixture()
        for block in rows:
            for row in block:
                row['tokens'] = [17, 200006]
                row['generated'] = 2
                row['token_times_ns'] = [10, 20]
        report = analyze(rows)
        self.assertTrue(report['passed'])
        self.assertFalse(report['cases'][0]['checks'][0]['decode_checked'])

    def test_out_of_order_timestamps(self):
        rows = fixture()
        rows[1][1]['token_times_ns'][4] = 1
        with self.assertRaises(ValueError):
            analyze(rows)


if __name__ == '__main__':
    unittest.main()
