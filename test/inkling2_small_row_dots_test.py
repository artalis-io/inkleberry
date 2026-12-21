# SPDX-License-Identifier: Apache-2.0
"""Keep the archived core-1 host comparison reproducible from the current driver."""
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest


DRIVER = Path(__file__).with_name("inkling2_small_text.c")
GENERATOR = DRIVER.resolve().parents[1] / "docs/performance/small-decode/row-dots.py"


class RowDots(unittest.TestCase):
    def generate(self, arm, source):
        return subprocess.run([sys.executable, "-B", GENERATOR, "--quad-host", arm],
                              input=source, capture_output=True)

    def test_published_sources(self):
        for arm, expected in (
            ("control", "121ad25eca5d08c2b9ffc50931788a3b011dad30f99029cbd173d9e6710cbc43"),
            ("mix", "f69e3acb39b2062f04ed70e7aa30e5100a0836e4064fdb047dca88a3e0e75762"),
        ):
            with self.subTest(arm=arm):
                result = self.generate(arm, DRIVER.read_bytes())
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(hashlib.sha256(result.stdout).hexdigest(), expected)

    def test_current_operators(self):
        result = subprocess.run([sys.executable, "-B", GENERATOR, "--quad-host", "mix",
                                 "--current-api"], input=DRIVER.read_bytes(), capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(b"cpu/decoder.h", result.stdout)
        self.assertNotIn(b"IFN_INKLING_", result.stdout)
        self.assertIn(b"cpu/small_attention.h", result.stdout)
        self.assertEqual(result.stdout.count(b"scores, IFN_SMALL_MAX_CONTEXT, projected)"), 2)

    def test_unknown_driver_cannot_claim_archived_profile(self):
        result = self.generate("mix", DRIVER.read_bytes() + b"\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"pinned four-row", result.stderr)
        self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
