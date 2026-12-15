"""Accounting and capture checks for isolated Small placement replay."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_placement import placement, replay, windows
from inkling2_small_blocks import resident_bytes
from summarize_small_placement import summarize


class Placement(unittest.TestCase):
    def test_splits(self):
        trace = [(0, list(range(8))*2), (47, list(range(8)))]
        plans = placement(trace)
        budgets = [8 * resident_bytes(47)] * 2
        whole = replay(trace, plans["layer"], budgets)
        self.assertEqual(whole["picks"], [16, 8])
        self.assertEqual(whole["peer_payload"], 0)
        self.assertEqual(whole["uploaded"], [8*resident_bytes(0), 8*resident_bytes(47)])
        for name in ("stripe", "balanced"):
            self.assertTrue(all(sum(row) == 192 for row in plans[name]))
            result = replay(trace, plans[name], budgets)
            self.assertEqual(result["sum_window_max_picks"], 12)
            self.assertEqual(result["peer_payload"], (3 + 12)*4608*4)
            self.assertEqual(result["sum_window_max_upload"]*2, sum(whole["uploaded"]))
            self.assertEqual(sum(result["uploaded"]), sum(whole["uploaded"]))

    def test_budget(self):
        trace = [(0, list(range(8)))]
        with self.assertRaises(ValueError):
            replay(trace, placement(trace)["stripe"], [3*resident_bytes(0)]*2)

    def test_sweeps(self):
        rows = [(rep, 0, mode, 20 if rep < 0 else 4-mode)
                for rep in range(-1, 6) for mode in range(3)]
        self.assertEqual(summarize(rows, 1)["balanced"]["interval"], [2, 2])
        for bad in (rows[:-1], rows+[rows[-1]], [(0, 0, -1, 1)], [(1, 0, 1, float("nan"))]):
            with self.assertRaises(ValueError):
                summarize(bad, 1)

    def test_partial(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"routes"
            path.write_text(json.dumps([0, list(range(8))*1024]))
            capture = windows(path, 1024)
            self.assertEqual(next(capture)[0], 0)
            with self.assertRaises(ValueError):
                next(capture)
            for record in ([1, list(range(8))*1024], [0, [0]*8192], [0, [0]*8]):
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    next(windows(path, 1024))


if __name__ == "__main__":
    unittest.main()
