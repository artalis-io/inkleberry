"""Small external replay protocol tests. No engine or GPU required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_maya import requests, summarize


class MayaReplay(unittest.TestCase):
    def setUp(self):
        self.report = dict(prompts=[[1, 2]], generate=3)
        self.lines = ["@READY ctx 5", "@TOK 3", "@TOK 4", "@TOK 5", "@END length 2 0 0.5 0.1"]

    def test_exact_requests_and_transition_count(self):
        self.assertEqual(list(requests(self.report, 1)), ["GEN 3 0 1 0 - 1,2"])
        row, = summarize(self.report, 1, self.lines, 0)
        self.assertEqual((row["prefill_tps"], row["decode_tps"]), (4, 20))
        with self.assertRaisesRegex(ValueError, "prefix"):
            list(requests(self.report, 2))
        one = dict(prompts=[[1], [2]], generate=1)
        lines = self.lines[:1] + ["@TOK 2", "@END length 1 0 1 0"] * 4
        self.assertEqual([r["decode_tps"] for r in summarize(one, 2, lines, 0)], [None] * 4)

    def test_separate_device_counters(self):
        stats = [f"@BYTES {step} {gpu} {10 + i*(gpu+1)} 2 3"
                 for i, step in enumerate(("start", "prompt", "decode")) for gpu in range(2)]
        lines = self.lines[:1] + stats[:4] + self.lines[1:-1] + stats[4:] + self.lines[-1:]
        row, = summarize(self.report, 1, lines, 2)
        self.assertEqual([g["upload_bytes"] for g in row["prefill_per_gpu"]], [1, 2])
        for bad in (lines[0:2] + lines[3:], lines[:1] + stats[1:2] + lines[2:],
                    lines[:-2] + ["@BYTES decode 1 0 0 0"] + lines[-1:]):
            with self.assertRaises(ValueError):
                summarize(self.report, 1, bad, 2)
        with self.assertRaises(ValueError):
            summarize(self.report, 1, lines, 0)

    def test_reject_incomplete_or_cached_measurements(self):
        for bad in (self.lines[:-1], self.lines + self.lines[1:], self.lines[1:], self.lines[:2]+self.lines[3:],
                    self.lines[:-1]+["@END length 2 1 1 1"], self.lines[:-1]+["@END length 2 0 nan 1"],
                    self.lines[:-1]+["@END cancelled 2 0 1 1"]):
            with self.assertRaises(ValueError):
                summarize(self.report, 1, bad, 0)
