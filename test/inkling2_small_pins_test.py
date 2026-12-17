"""Fixed-route host pin analysis, no CUDA or checkpoint required."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_pins import coverage, resident_bytes, select, schedule, summarize


class PinCoverage(unittest.TestCase):
    def test_mixed_schedule(self):
        trace = dict(decode_fills=[[[], []], [[[1, 4], [1, 2]], [[1, 3]]]])
        visits = list(schedule(trace, {(1, 2), (1, 3)}))
        self.assertEqual(visits, [(0, 1, 2, 1, 2, 1)])
        lines = [f"{r} {m} 0 1 2 1 {d} 10 {20 + d}" for r in range(4)
                 for m in (range(2) if r % 2 == 0 else (1, 0)) for d in range(2)]
        rows = list(summarize([visits[0][:4]], [None], iter(lines), mixed=True))
        self.assertEqual([r["mode"] for r in rows], [0, 1, 1, 0, 0, 1, 1, 0])
        self.assertEqual(rows[0]["ms"], 11e-6)

    def test_exact_budget(self):
        scores = {(0, 0): 3, (0, 2): 5, (40, 0): 4, (47, 1): 7}
        options = [subset for i in range(5) for subset in combinations(scores, i)]

        def size(keys):
            return sum(resident_bytes(k[0]) for k in keys)

        def value(keys):
            return sum(resident_bytes(k[0]) * scores[k] for k in keys)

        for budget in map(size, options):
            chosen = select(scores, budget)
            self.assertLessEqual(size(chosen), budget)
            self.assertEqual(value(chosen), max(value(s) for s in options if size(s) <= budget))
        with self.assertRaises(ValueError):
            select(scores, -1)

    def test_exclude_resident_and_isolate_future(self):
        nv = resident_bytes(0)
        trace = dict(initial=[[[0, 0]], []], demand=[{"0": 9, "1": 4, "2": 1}],
                     decode_fills=[[[[0, 2]], [[0, 1]]], [[[0, 2]], []]])
        result, chosen = coverage(trace, nv, {(0, 2)})
        self.assertEqual(chosen, {(0, 1)})
        self.assertEqual(result["new_bytes"], nv)
        self.assertEqual(result["previous_covered"], 2 * nv)
        self.assertEqual(result["prompt"]["covered"], 0)
        self.assertEqual(result["nonresident"]["covered"], nv)
        self.assertEqual(result["oracle"]["covered"], 2 * nv)
        self.assertEqual(result["nonresident"]["both"], 0)
        self.assertEqual(coverage(trace, 2 * nv, chosen)[0]["nonresident"]["both"], 1)
        trace["decode_fills"] = []
        self.assertEqual(coverage(trace, nv, chosen)[1], chosen)
