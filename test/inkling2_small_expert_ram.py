#!/usr/bin/env python3
"""Exercise the standalone Small loader's bounded expert cache."""

from pathlib import Path
import tempfile
import unittest

from inkling2_small_text import ExpertRAM


class ExpertRAMTest(unittest.TestCase):
    def setUp(self):
        self.cache = ExpertRAM(6)
        self.addCleanup(self.cache.files.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name) / "data.bin"
        self.data.write_bytes(b"abcdefghijklmnopqrstuvwxyz")

    def get(self, key, start, size):
        return self.cache.get(key, size, lambda: self.cache.read(self.data, start, size))

    def test_reads_exact_ranges_and_evicts_least_recently_used(self):
        first = self.get("a", 1, 3)
        self.assertEqual(self.get("b", 6, 3), b"ghi")
        self.assertIs(self.get("a", 1, 3), first)
        self.assertEqual(self.get("c", 9, 3), b"jkl")
        self.assertEqual(list(self.cache.entries), ["a", "c"])
        self.assertEqual(self.cache.report()["pread_payload_bytes"], 9)
        self.assertEqual(self.cache.report()["peak_resident_payload_bytes"], 6)
        self.assertEqual(self.cache.report()["hits"], 1)
        self.assertEqual(self.cache.report()["evictions"], 1)

    def test_oversized_expert_is_borrowed_without_admission(self):
        self.get("a", 0, 3)
        direct = self.get("big", 18, 8)
        self.assertIs(self.cache.current, direct)
        self.assertEqual(direct, b"stuvwxyz")
        self.assertEqual(self.cache.resident, 3)
        self.get("a", 0, 3)
        self.assertIsNone(self.cache.current)

    def test_short_read_does_not_publish_partial_expert(self):
        with self.assertRaisesRegex(RuntimeError, "Short expert read"):
            self.get("truncated", 25, 2)
        self.assertNotIn("truncated", self.cache.entries)
        self.assertEqual(self.cache.resident, 0)
        self.assertEqual(self.cache.report()["pread_payload_bytes"], 1)


if __name__ == "__main__":
    unittest.main()
