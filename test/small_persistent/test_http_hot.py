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
