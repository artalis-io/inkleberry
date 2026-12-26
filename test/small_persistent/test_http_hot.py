# SPDX-License-Identifier: Apache-2.0
"""S-V7 schedule and evidence regression checks."""
from collections import Counter
import unittest

from http_hot import ARMS, RUNS, schedule, signature


class Hot(unittest.TestCase):
    def test_control_bracket(self):
        self.assertEqual(len(set(RUNS)), 3)
        self.assertEqual(RUNS[1], 'candidate')
        self.assertFalse(set(RUNS) & {'before', 'after', 'complete', 'exit-status'})
        seq = list(schedule())[2:]
        self.assertEqual(len(seq), 54)
        self.assertEqual(Counter(row[0] for row in seq[::3]), {arm: 6 for arm in ARMS})
        self.assertEqual(len(set(k for arm, k, _ in seq[2::3] if arm == 'unrelated')), 6)

    def test_full_width_and_route_identity(self):
        mask = 1 << (384*48-1)
        result = signature({}, [(mask, 1)])
        self.assertNotEqual(result, signature({}, [(mask+1, 1)]))
        self.assertNotEqual(result, signature({}, [(mask, 2)]))
        self.assertNotEqual(result, signature({'answer': 1}, [(mask, 1)]))

    def test_paired_costs_and_output_drift(self):
        from hot_report import compare

        def run(multiplier):
            rows = []
            for arm, key, m in schedule():
                phase = dict(ns=1000000 * (multiplier if key == 'logo' else 1), uploads=1, bytes=20)
                rows.append(dict(arm=arm, key=key, n=25, m=m, signature=key, prefill=phase,
                                 decode=phase, retained=1))
            return rows

        controls = [run(1), run(2), run(1)]
        report = compare(controls)
        self.assertEqual(report['logo']['pair_ms']['delta_pct_control1'], [50]*3)
        self.assertEqual(report['routes']['pair_ms']['delta_pct_control2'], [0]*3)
        controls[1][-1]['signature'] = 'mismatch'
        with self.assertRaises(ValueError):
            compare(controls)
        with self.assertRaises(ValueError):
            compare(controls[:2])
