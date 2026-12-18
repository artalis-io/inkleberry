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
from compare_small_suffix import verify_events
from analyze_small_suffix import Suffix, check_native, matches


class ShortSuffix(unittest.TestCase):
    def test_reject_incorrect_event_accounting(self):
        prompt = [1, 2, 3, 4, 0, 1, 2, 3]
        tokens = [4, 0, 7, 8]
        verify_events(prompt, tokens, [[0, 2], [-1, 1]], [.04, .03])
        for events, times in (([[0, 2]], [.04]), ([[0, 2], [-1, 1]], [.04, 0]),
                              ([[1, 2], [-1, 1]], [.04, .03]),
                              ([[0, 1], [-1, 1]], [.04, .03])):
            with self.assertRaises(ValueError):
                verify_events(prompt, tokens, events, times)

    def test_latest_match_overlap_and_window(self):
        for length, window in [(0, 5), (4, 4)]:
            with self.assertRaises(ValueError):
                Suffix(length, window)
        index = Suffix(2, 5)
        for t in (1, 2, 0, 1, 2):
            index.push(t)
        self.assertEqual(index.predict(), 0)
        index.push(1)
        self.assertIsNone(index.predict())
        index.push(2)
        self.assertEqual(index.predict(), 1)
        self.assertEqual(list(matches([1]*4, [1, 1, 2, 1], 4, 8192)), [1, 0, -1])

    @unittest.skipUnless(shutil.which("cc"), "C compiler required")
    def test_native_suffix_isolation_and_expiry(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "suffix"
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-DIFN_SMALL_SUFFIX_REPLAY", ROOT / "test/inkling2_small_suffix.c",
                            "-o", exe], check=True)
            prefix = [1, 2, 3, 4, 0]
            requests = [(prefix + [9]*n + prefix[:3], {"tokens": [4, 0, 9]})
                        for n in (8183, 8184)]
            requests.extend([([1, 2, 3], {"tokens": [4, 0]}),
                             ([0]*9000, {"tokens": [0]*100}),
                             (prefix*10, {"tokens": [4, 0, 1, 2, 3, 4, 8]})])
            check_native(requests, exe)
            for data in ("1 2 0 1", "1 2 0 -1 1", "32767 2"):
                self.assertNotEqual(subprocess.run([exe], input=data, text=True).returncode, 0)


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
