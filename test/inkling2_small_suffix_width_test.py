"""Causal multi-token lookup replay and expert footprint checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_suffix_width import footprint, proposals, resident_bytes, schedule


class Width(unittest.TestCase):
    def test_overlap_uses_only_committed_prefix(self):
        for future in ([7, 7, 7], [9, 8, 7]):
            self.assertEqual(next(proposals([7]*4, [7, *future], 4)), (7, 7, 7))
        self.assertEqual(next(proposals([2, 1, 2, 1, 2], [1, 0], 4)), (2, 1, 2))

    def test_stop_at_first_mismatch_and_charge_tail(self):
        for n in range(4):
            tokens = [7]+[7]*n+[9]*(4-n)
            events, totals = schedule([7]*4, tokens, [1]*4, 4)
            self.assertEqual(events, [[7, n+1]]+[[-1, 1]]*(3-n))
            self.assertEqual(totals["scalar_s"], 3-n)
            self.assertEqual(totals["useful"], n+1)
            self.assertEqual(totals["steps"], 4)

    def test_ignore_unobserved_rejected_routes(self):
        size = sum(map(resident_bytes, range(48)))
        routes = [(layer, list(range(i, i+8))) for i in [8, 0, 0, 2, 2] for layer in range(48)]
        events = [[5, 1], [1, 4]]
        self.assertEqual(footprint(events, routes),
                         dict(serial=32*size, two_pairs=16*size, grouped=10*size, incremental=2*size))
        with self.assertRaises(ValueError):
            footprint(events, routes + routes)
