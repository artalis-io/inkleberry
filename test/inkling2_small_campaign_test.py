"""Accounting tests for independent Small prompt and decode phases."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_campaign import summarize


class Campaign(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pipeline.json"
        self.run_data = dict(tokens=[[1, 2, 3], [4, 5]], logits_sha256=["a", "b"],
                             wall=dict(seconds=5, tokens=5, ttft=[1, 2],
                                       experts=dict(misses=0, hits=6*384, upload_bytes=0)),
                             prefill=dict(seconds=2, tokens=3), decode=dict(seconds=3, tokens=3),
                             intervals=[[2, 2], [3]])

    def read(self, **extra):
        data = dict(mode="overlap", prompts=[[1, 2], [3]], runs=[self.run_data, self.run_data])
        self.path.write_text(json.dumps({**data, **extra}))
        return summarize(self.path)

    def test_denominators(self):
        result = self.read()
        self.assertEqual(result["repeat"]["decode"][0], 1)
        self.assertEqual(result["repeat"]["prefill"][0], 1.5)
        self.assertEqual(result["repeat_itl_ms"], [2000, 3000, 3000])
        self.assertEqual(result["runs"][1]["lane_tps"], [.5, 1/3])

    def test_phase_count(self):
        self.run_data["decode"]["tokens"] = 5
        with self.assertRaises(ValueError):
            self.read()

    def test_real_expert_count(self):
        self.run_data["wall"]["experts"]["hits"] -= 1
        with self.assertRaises(ValueError):
            self.read()

    def test_drift(self):
        with self.assertRaises(ValueError):
            self.read(runs=[self.run_data, dict(self.run_data, logits_sha256=["a", "c"])])

    def test_mixed(self):
        with self.assertRaises(ValueError):
            self.read(mode="mixed")


if __name__ == "__main__":
    unittest.main()
