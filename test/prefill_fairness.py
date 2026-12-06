#!/usr/bin/env python3
"""CPU checks for interval accounting and actual-token prompt calibration."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import prefill_fairness as fairness


class Fairness(unittest.TestCase):
    def test_gap_crossing_injection_is_included(self):
        value = fairness.gaps([1., 1.01, 1.02, 2., 2.01], 1.025, 1.9)
        self.assertEqual(value['count'], 1)
        self.assertAlmostEqual(value['maximum'], .98)

    def test_completed_prearrival_intervals_exclude_stall(self):
        entered = 1.025
        values = [t for t in [1., 1.01, 1.02, 2.] if t <= entered]
        value = fairness.gaps(values, values[0], entered)
        self.assertEqual(value['count'], 2)
        self.assertLess(value['maximum'], .02)

    def test_missing_and_nonmonotonic_intervals_fail(self):
        for times, start, end in [([1.], 0, 2), ([2., 1.], 0, 3), ([1., 2.], 3, 4)]:
            with self.subTest(times=times), self.assertRaises(ValueError):
                fairness.gaps(times, start, end)

    def test_calibration_uses_counter_and_preserves_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            def count(counter, model, body, path):
                self.assertEqual(body['temperature'], 0)
                self.assertTrue(body['stream_options']['include_usage'])
                self.assertTrue(body['messages'][0]['content'].endswith(fairness.PREFIX+'ALPHA'))
                return 43+body['messages'][0]['content'].count('x ')
            with patch.object(fairness, 'count_request', side_effect=count) as measured:
                for target in (128, 2048, 8192, 16384):
                    body, actual = fairness.incoming(None, None, target, Path(tmp)/'input.json')
                    self.assertEqual(actual, target)
                    self.assertLess(len(body['messages'][0]['content'].encode()), 65536)
                self.assertGreater(measured.call_count, 4)

    def test_pending_boundary_requires_work_and_incomplete_prompt(self):
        self.assertEqual(fairness.pending_slice_count(40, 41, 16384), 1)
        self.assertEqual(fairness.pending_slice_count(40, 47, 16384), 7)
        for before, after in ((40, 40), (40, 39), (40, 48), (40, 41.5)):
            with self.subTest(after=after), self.assertRaises(ValueError):
                fairness.pending_slice_count(before, after, 16384)

    def test_impossible_calibration_fails_closed(self):
        with patch.object(fairness, 'count_request', return_value=7), self.assertRaises(ValueError):
            fairness.incoming(None, None, 2048, Path('/unused'))


if __name__ == '__main__':
    unittest.main()
