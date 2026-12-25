# SPDX-License-Identifier: Apache-2.0
"""Check S-V12 replay boundaries and outlier coverage."""
import unittest

import http_holdout
import http_zero
from zero_report import verify_traffic


class Zero(unittest.TestCase):
    def test_focus_after_replay(self):
        plan = list(http_zero.sequence())
        original = list(http_holdout.sequence())
        self.assertEqual(plan[:len(original)], original)
        extra = plan[len(original):]
        self.assertEqual(len(extra), 36)
        for index in (1, 3):
            arm = [key for name, key, _ in extra if name == f'focus{index}']
            self.assertEqual(arm[::3], [f'essay{index}']*6)
            self.assertEqual(arm[1::3], [f'chart{index}']*6)
            self.assertCountEqual(arm[2::3], [f'essay{index}', f'essay{index+6}']*3)

    def test_forecast_requires_both_phases(self):
        row = dict(arm='repeat', key='chart1', m=5, prefill=dict(uploads=2, bytes=20),
                   decode=dict(uploads=3, bytes=30))
        forecast = dict(arm='repeat', key='chart1', calls=5,
                        totals={'default': [2, 20, 3, 30], 'absent-cap-0': [3, 30, 2, 20]})
        verify_traffic(row, forecast, 'default')
        with self.assertRaisesRegex(ValueError, 'traffic'):
            verify_traffic(row, forecast, 'absent-cap-0')
        with self.assertRaisesRegex(ValueError, 'order'):
            verify_traffic(dict(row, key='chart3'), forecast, 'default')
