# SPDX-License-Identifier: Apache-2.0
"""Negative controls for heterogeneous stream replay."""

import unittest

from http_varied import cases, verify


class Varied(unittest.TestCase):
    def test_schedule(self):
        plan = list(cases(lambda prompt, limit: (prompt, limit)))
        self.assertEqual(len(plan), 4)
        self.assertEqual(len({case[0] for case in plan}), len(plan))
        for _, peer, incoming, delay, cut in plan:
            self.assertGreater(delay, 0)
            self.assertGreater(cut, 1)
            self.assertLess(cut, incoming[1])
            self.assertLess(incoming[1], peer[1])
            self.assertNotEqual(peer[0], incoming[0])

    def test_replay(self):
        expected = {"content": "Budapest", "reasoning_content": "Magyarország"}
        verify(expected, expected)
        for channel in expected:
            prefix = {**expected, channel: expected[channel][:-1]}
            verify(prefix, expected, partial=True)
            with self.assertRaises(ValueError):
                verify(prefix, expected)
            for partial in (True, False):
                with self.assertRaises(ValueError):
                    verify({**expected, channel: "wrong"}, expected, partial=partial)
        with self.assertRaises(ValueError):
            verify(dict.fromkeys(expected, ""), expected, partial=True)


if __name__ == "__main__":
    unittest.main()
