# SPDX-License-Identifier: Apache-2.0
"""Verify the frozen prefix, independent targets and input drift checks."""
from collections import Counter
import unittest

import http_four
import http_holdout
import http_zero
from four_report import verify_inputs


class Four(unittest.TestCase):
    def test_schedule(self):
        original = list(http_zero.sequence())
        plan = list(http_four.sequence())
        self.assertEqual(plan[:len(original)], original)
        extra = plan[len(original):]
        self.assertEqual(extra[1::3], [('unseen', f'chart{i}', 16) for i in range(6, 12)])
        self.assertEqual(sum(a == b for a, b in zip(extra[::3], extra[2::3])), 3)

    def test_new_targets(self):
        charts = [http_holdout.chart(i) for i in range(12)]
        self.assertEqual(len(set(url for url, _ in charts)), 12)
        self.assertEqual(Counter(answer for _, answer in charts[6:]), dict(red=2, green=2, blue=2))
        for (_, old), (_, new) in zip(charts[:6], charts[6:]):
            self.assertNotEqual(old, new)

    def test_manifest(self):
        current = {f'chart{i}': [1024, str(i)] for i in range(12)}
        original = dict(list(current.items())[:6])
        verify_inputs(current, original)
        for key in ('chart1', 'chart7'):
            with self.assertRaises(ValueError):
                verify_inputs(dict(current, **{key: current['chart0']}), original)
