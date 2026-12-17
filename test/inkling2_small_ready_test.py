"""Two independent Small histories on a shared pair of devices."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_ready import attention_work, intersections, readiness


class ReadyWindows(unittest.TestCase):
    def test_intersection_caps_each_window(self):
        result = intersections([(1, 25), (30, 32)], [(5, 10, 4), (15, 31, 20)])
        self.assertEqual(result, dict(windows=2, with_dma=2, wait_ns=21,
                                      intersect_ns=16, capped_ns=15))
        with self.assertRaises(ValueError):
            intersections([], [(1, 4, 1), (3, 5, 2)])

    def test_only_local_work_counts(self):
        lanes = [[1, 10, 15, (30, 45)], [14, 33, 40, (60, 75)]]
        heads = [(40, 43), (70, 72)]
        copies = [[(31, 38), (50, 60)], [(30, 36)]]
        work = attention_work([(15, 21), (40, 47)], [(15, 19), (17, 20), (41, 43)])
        self.assertEqual(work, {15: 5, 40: 2})
        result = readiness(lanes, heads, copies, 1, work)
        self.assertEqual(result["head"]["capped_ns"], 3)
        self.assertEqual(result["after_transfer"]["capped_ns"], 2)
        self.assertEqual(result["dma_ns"], [17, 6])
        with self.assertRaises(ValueError):
            readiness(lanes, heads[::-1], copies, 1, work)
        with self.assertRaises(ValueError):
            readiness(lanes, heads, [copies[0], [(30, 36), (34, 39)]], 1, work)

    def test_incomplete_attention(self):
        for kernels in ([], [(1, 5)], [(4, 12)]):
            with self.assertRaises(ValueError):
                attention_work([(3, 10)], kernels)
