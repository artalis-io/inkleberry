"""Small external replay protocol tests. No engine or GPU required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_maya import matched_replay, pinned_startup, requests, summarize


class MayaReplay(unittest.TestCase):
    def setUp(self):
        self.report = dict(prompts=[[1, 2]], generate=3)
        self.lines = ["@READY ctx 5", "@TOK 3", "@TOK 4", "@TOK 5", "@END length 2 0 0.5 0.1"]

    def test_pinned_startup_requires_both_devices_and_no_fallback(self):
        startup = ["expert parallel over 2 GPUs (peer access on)",
                   "kv cache: FP16 (3.00 GiB across 48 layers)",
                   "experts in pinned (mmap+register) memory: 323.0 GiB; allocating 0.0 s",
                   "expert cache, GPU 0: 3921 slots across 2 pools (70.1 GiB)",
                   "expert cache, GPU 1: 3921 slots across 2 pools (70.1 GiB)"]
        run = ["@READY ctx 32768"] + self.lines[1:]
        self.assertEqual(list(pinned_startup(startup + run)), run)
        for bad in (startup[1:], startup[:-1], startup + startup[-1:],
                    startup + ["warm: 30 experts"],
                    ["maya-ik2: warning: cudaHostRegister failed on 1 layers (running pageable)"] + startup,
                    [line.replace("FP16", "FP8 E4M3") for line in startup],
                    [line.replace("3921", "0") for line in startup]):
            with self.assertRaises(ValueError):
                list(pinned_startup(bad + run))
        with self.assertRaises(ValueError):
            list(pinned_startup(startup + self.lines))

    def test_matched_panel_checks_input_bytes_and_build(self):
        stdin = b"GEN 3 0 1 0 - 1,2\nQUIT\n"
        with self.assertRaisesRegex(ValueError, "executable"):
            matched_replay(self.report, 1, self.lines, 0, b"wrong", stdin)
        with patch("benchmark_small_maya.hashlib.sha256") as digest:
            digest.return_value.hexdigest.return_value = (
                "d14d1c1df297e4e484e1054c956a5e57df9a99f5249aeb70087aa3b0e0fec8b7")
            with self.assertRaisesRegex(ValueError, "stdin"):
                matched_replay(self.report, 1, self.lines, 0, b"", stdin.replace(b"1,2", b"2,1"))
            with self.assertRaisesRegex(ValueError, "executable"):
                matched_replay(self.report, 1, self.lines, 2, b"", stdin)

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
