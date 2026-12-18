"""Small score-release accounting on synthetic paired timelines."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_head import windows


class HeadWindows(unittest.TestCase):
    def setUp(self):
        # Bodies run 0..4 and heads 4..8. Pairs 0 and 1 wait together
        # while pair 3 owns the body. Several post-readback windows overlap.
        self.run = dict(wall_seconds=10, decode_seconds=10,
                        lanes=[dict(emissions=[0, 9]) for _ in range(8)],
                        stage_spans=[
                            [(0, i, i+1), (1, i+1, i+1.5), (0, i+4, i+5)]
                            for i in range(4)])

    def test_waiters_sum_but_host_windows_union(self):
        costs, waits = windows(self.run)
        self.assertEqual(waits, [2.5]*4)
        self.assertEqual(costs["body"] + costs["head"] + costs["idle"], 10)
        self.assertEqual(costs["wait_body"], 4.5)
        self.assertEqual(costs["wait_later_body"], 3)
        self.assertEqual(costs["wait_head"], 5.5)
        self.assertEqual(costs["publish_head"], 3)
        self.assertEqual(costs["publish_idle"], 1)

    def test_ownership_conflict(self):
        self.run["stage_spans"][0][2] = (0, 3.9, 5)
        with self.assertRaises(ValueError):
            windows(self.run)

    def test_unequal_pair(self):
        self.run["lanes"][1]["emissions"][1] = 8
        with self.assertRaises(ValueError):
            windows(self.run)

    def test_unpublished_output(self):
        self.run["stage_spans"][3][2] = (0, 7, 9.1)
        with self.assertRaises(ValueError):
            windows(self.run)

    def test_equal_boundary_is_not_preemptible(self):
        self.run["stage_spans"][0][1] = (1, 1, 2)
        costs, waits = windows(self.run)
        self.assertEqual(sum(waits), 9.5)
        self.assertEqual(costs["wait_later_body"], 2)

    def test_invalid_start(self):
        self.run["lanes"][1]["emissions"][0] = float("nan")
        with self.assertRaises(ValueError):
            windows(self.run)
