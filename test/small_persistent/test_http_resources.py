# SPDX-License-Identifier: Apache-2.0
"""Exercise the sustained HTTP resource gates without GPUs."""

import os
import unittest
from unittest.mock import patch

from http_resources import WAVES, growth, snapshot


class Resources(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "pid": 42,
                "GPU-a": 90000,
                "GPU-b": 91000,
                "RssAnon": 500,
                "VmPin": 0,
                "VmLck": 0,
                "VmSwap": 0,
                "threads": 20,
                "fds": 50,
            }
            for _ in range(WAVES)
        ]

    def test_endurance(self):
        extra = self.rows + self.rows
        with self.assertRaises(ValueError):
            growth(extra)
        with self.assertRaises(ValueError):
            growth(self.rows[:-1], endurance=True)
        self.assertEqual(growth(extra, endurance=True)["fds"], 0)
        extra[40] = {**extra[40], "pid": 43}
        with self.assertRaises(ValueError):
            growth(extra, endurance=True)

    def test_idle_medians(self):
        self.rows[0]["RssAnon"] = 0
        self.rows[-1]["fds"] += 1
        for row in self.rows[-5:]:
            row["RssAnon"] += 32
        changes = growth(self.rows)
        self.assertEqual(changes["RssAnon"], 32)
        self.assertEqual(changes["fds"], 0)

    def test_growth(self):
        for field in self.rows[0]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                growth(
                    self.rows[:-3]
                    + [
                        {**row, field: row[field] + (33 if field == "RssAnon" else 1)}
                        for row in self.rows[-3:]
                    ]
                )

    def test_missing_wave_or_device(self):
        with self.assertRaises(ValueError):
            growth(self.rows[:-1])
        self.rows[12]["GPU-c"] = self.rows[12].pop("GPU-b")
        with self.assertRaises(ValueError):
            growth(self.rows)

    @unittest.skipUnless(os.path.exists("/proc/self/status"), "requires Linux procfs")
    @patch("http_resources.subprocess.check_output")
    def test_process_filter(self, query):
        pid = os.getpid()
        query.return_value = (
            f"GPU-a, {pid}, 410\nGPU-a, {pid + 1}, 9\nGPU-b, {pid}, 420\n"
        )
        self.assertEqual(snapshot(pid)["GPU-a"], 410)
        for output in (
            f"GPU-a,{pid},410\n",
            f"GPU-a,{pid},410\nGPU-a,{pid},420\n",
            f"GPU-a,{pid},410\nGPU-b,{pid},N/A\n",
        ):
            query.return_value = output
            with self.assertRaises(ValueError):
                snapshot(pid)


if __name__ == "__main__":
    unittest.main()
