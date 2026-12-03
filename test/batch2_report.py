#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('qualify_batch2', Path(__file__).resolve().parents[1] / 'tools/qualify_batch2.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    rows = []
    for pair in range(3):
        rows.append(dict(kind='workload', pair=pair, cases=[[0, 2], [3, 5], [4, 6]][pair], prompt_tokens=[20, 50]))
        for rep in range(11):
            for grouped in [0, 1, 0]:
                rows.append(dict(kind='pair', grouped_head=grouped, reverse=rep % 2, cancel_lane=-1,
                                 repetition=rep, counts=[10, 10], decode_tokens=18, decode_ns=100,
                                 wall_ns=200, handoff_ns=10, history_bytes_per_lane=256, **{'pass': True}))
        for lane in range(2):
            rows.append(dict(kind='head_logits', argmax_equal=True, max_abs=0, differing=0, **{'pass': True}))
            for rep in range(11):
                rows.append(dict(kind='head_timing', repetition=rep, control_before_ms=2, candidate_ms=1,
                                 control_after_ms=2))
            rows.append(dict(kind='pair', grouped_head=1, reverse=lane, cancel_lane=lane,
                             repetition=11, counts=[4, 10] if lane == 0 else [10, 4], decode_tokens=12, decode_ns=100,
                             wall_ns=200, handoff_ns=10, history_bytes_per_lane=256, **{'pass': True}))
    return rows


class BatchReceipt(unittest.TestCase):
    def test_complete(self):
        result = module.analyze(fixture(), {"exit_code": 0})
        self.assertTrue(result['passed'])
        self.assertEqual(len(result['panels']), 3)
        self.assertEqual(result['panels'][0]['head_gain']['median'], 1)

    def test_rejects_bad_evidence(self):
        source = fixture()
        for field, value in [('pass', False), ('decode_tokens', 0), ('decode_ns', 0),
                             ('wall_ns', 100), ('counts', [10, 11]), ('grouped_head', 1),
                             ('repetition', 4), ('reverse', 1)]:
            rows = copy.deepcopy(source)
            rows[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.analyze(rows, {"exit_code": 0})
        with self.assertRaises(ValueError):
            module.analyze(source[:-1], {"exit_code": 0})

    def test_explicit_variant_keeps_shared_head_constant(self):
        rows = fixture()
        for row in rows:
            if row['kind'] == 'pair':
                row['variant'] = row['grouped_head']
                row['grouped_head'] = 1
        self.assertTrue(module.analyze(rows, {'exit_code': 0})['passed'])
        rows[1]['variant'] = 1
        with self.assertRaises(ValueError):
            module.analyze(rows, {'exit_code': 0})

    def test_group_level_provenance(self):
        rows = fixture()
        for row in rows:
            if row['kind'] == 'pair':
                row['group_level'] = 4 if row['grouped_head'] else 0
        result = module.analyze(rows, {'exit_code': 0})
        self.assertEqual(result['candidate_group_level'], 4)
        self.assertIn('controller launch coalescing', result['scope'])
        rows[2]['group_level'] = 5
        with self.assertRaises(ValueError):
            module.analyze(rows, {'exit_code': 0})
        rows[2]['group_level'] = 4
        rows[1]['group_level'] = 4
        with self.assertRaises(ValueError):
            module.analyze(rows, {'exit_code': 0})

    def test_requires_successful_process_completion(self):
        for report in [{}, {'exit_code': 1}, {'exit_code': False}, None]:
            with self.subTest(report=report), self.assertRaises(ValueError):
                module.analyze(fixture(), report)

    def test_rejects_failed_logits(self):
        rows = fixture()
        next(row for row in rows if row['kind'] == 'head_logits')['argmax_equal'] = False
        with self.assertRaises(ValueError):
            module.analyze(rows, {"exit_code": 0})

    def test_rejects_infinite_timing(self):
        rows = fixture()
        next(row for row in rows if row['kind'] == 'head_timing')['candidate_ms'] = float('inf')
        with self.assertRaises(ValueError):
            module.analyze(rows, {"exit_code": 0})


if __name__ == '__main__':
    unittest.main()
