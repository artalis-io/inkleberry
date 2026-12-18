"""Validate overlap timing and refuse partial expert replay logs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_slots import summarize


class Slots(unittest.TestCase):
    def setUp(self):
        self.log = [f"device={gpu} expected_bytes={1 << 30}" for gpu in (0, 1)]
        for i, depth in enumerate([1, 1]+[1, 2, 2, 1]*3):
            for gpu in (1, 0):
                start = (i+1)*20+gpu
                self.log.append(f"{i-2} {depth} {gpu} {1 << 30 if i else 0} {start} {start+10-depth}")

    def test_union(self):
        self.assertEqual(summarize(self.log), (2, {1: [10e-9]*6, 2: [9e-9]*6}))

    def test_reject_partial_or_invalid(self):
        for log in (self.log[:-1], self.log[1:], self.log+["bad"], self.log[:6]+self.log[4:-2]):
            with self.assertRaises(ValueError):
                summarize(log)
        for column, value in enumerate(["1", "2", "0", "0", "5", "61"]):
            line = self.log[6].split()
            line[column] = value
            with self.assertRaises(ValueError):
                summarize(self.log[:6]+[" ".join(line)]+self.log[7:])
