"""Small lookup opportunity accounting and native history isolation."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_small_lookup import schedule, summarize


class Lookup(unittest.TestCase):
    def test_partial_match_commits_correction_once_and_leaves_short_tail_scalar(self):
        row = schedule([2, 4, 3, 2, 1], [.01, .02, .03, .04, .05], 4)
        self.assertEqual((row["checks"], row["accepted"], row["scalar_steps"]), (1, 2, 2))
        summary = summarize([row], 4)
        self.assertAlmostEqual(summary["break_even_ms"], 60)
        self.assertAlmostEqual(summary["budget_40_ms"], 35)
        self.assertAlmostEqual(summary["free_verifier_tps"], 5/.09)

    def test_rejection_commits_one_and_miss_costs_no_check(self):
        row = schedule([-1, 0, 2, 1], [.1]*4, 2)
        self.assertEqual((row["checks"], row["accepted"], row["scalar_steps"]), (2, 1, 1))
        empty = summarize([schedule([-1]*3, [.1]*3, 2)], 2)
        self.assertIsNone(empty["break_even_ms"])
        self.assertAlmostEqual(empty["free_verifier_tps"], empty["scalar_tps"])

    def test_incomplete_or_impossible_trace(self):
        for match in ([3, 1], [-2, 0], [False, 1], [1]):
            with self.assertRaises(ValueError):
                schedule(match, [.1, .1], 2)
        with self.assertRaises(ValueError):
            schedule([0, 0], [.1, float("nan")], 2)

    @unittest.skipUnless(shutil.which("cc"), "C compiler required")
    def test_native_lookup_uses_only_committed_prefix(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "lookup"
            subprocess.run(["cc", "-std=c11", "-Isrc/engine", "test/inkling2_small_lookup.c",
                            "src/engine/lookup.c", "-o", exe], cwd=ROOT, check=True)
            prompt = [i % 32 for i in range(95)]
            def line(tokens):
                return " ".join(map(str, [len(prompt), len(tokens), *prompt, *tokens]))+"\n"
            data = line([31, 0, 1, 99, 2]) + line([31, 42]) + "1 2 31 0 1\n"
            result = subprocess.run([exe], input=data, text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout.split(), ["2", "1", "0", "-1", "0", "-1"])
            self.assertNotEqual(subprocess.run([exe], input="1 2 1 1", text=True).returncode, 0)
