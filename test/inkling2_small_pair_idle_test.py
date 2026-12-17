"""Synthetic schedules for Small stage-pair idle attribution."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_pair_idle import gaps, split_host


class PairIdle(unittest.TestCase):
    def test_overlap_prequeue_and_exit(self):
        data = gaps([(10, 40, 1), (50, 60, 2)], [
            (1, 8, 0, 3, "outside", 0),
            (14, 20, 12, 1, "router", 0),
            (15, 17, 13, 1, "nested", 0),
            (19, 24, 16, 1, "bank", 65536),
            (27, 30, 21, 1, "project", 0),
            (43, 45, 40, 1, "outside", 0),
            (52, 60, 52, 2, "resident", 0),
        ])
        self.assertEqual(data["totals"]["refill"], dict(
            host=2, submitted=5, exit=10, wall=30, active=13, calls=1, bytes=65536))
        self.assertEqual(data["edges"]["bank -> project"], dict(count=1, host=0, gap=3))
        self.assertEqual(data["totals"]["resident"], dict(
            host=2, submitted=0, exit=0, wall=10, active=8, calls=1))

    def test_interleaved_handoff_and_descriptor_spans(self):
        spans = {1: []}
        gaps([(10, 40, 1)], [(11, 12, 9, 2, "handoff", 92160),
                             (14, 17, 12, 1, "copy1:48", 48),
                             (27, 30, 25, 1, "copy1:48", 48)], spans)
        self.assertEqual(spans[1], [(17, 25)])
        self.assertEqual(split_host(spans[1], [(13, 18, "sync"), (20, 27, "info")]),
                         {"sync": 1, "info": 5})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            split_host(spans[1], [(13, 18, "sync"), (17, 22, "info")])

    def test_reject_incomplete_or_ambiguous(self):
        for ops in ([], [(9, 12, 8, 1)], [(14, 21, 11, 1)], [(14, 17, 9, 1)],
                    [(14, 17, 16, 1)], [(14, 17, 12, 2)], [(14, 17, 13, 1), (12, 13, 11, 1)]):
            with self.subTest(ops=ops), self.assertRaises(ValueError):
                gaps([(10, 20, 1)], [(*op, "kernel", 0) for op in ops])
        with self.assertRaisesRegex(ValueError, "ownership"):
            gaps([(10, 20, 1), (19, 30, 1)], [(12, 18, 11, 1, "kernel", 0)])
