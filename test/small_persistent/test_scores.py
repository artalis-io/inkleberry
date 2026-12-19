# SPDX-License-Identifier: Apache-2.0
"""Focused checks for independent route reconstruction and score saturation."""

from collections import Counter
import unittest

from replay import replay
from scores import paired


def panel(experts, uses):
    prompt = [(-1, layer, Counter({0: uses})) for layer in range(48)]
    return prompt + [(step, 0, Counter(experts)) for step in range(2)]


class TestScores(unittest.TestCase):
    def test_merge_order(self):
        a, b = panel([3, 1], 16), panel([1, 2], 64)
        ab = paired(a, b)
        self.assertEqual(ab[0], (-2, 0, Counter({0: 16})))
        self.assertEqual(ab[48], b[0])
        self.assertEqual(list(ab[96][2]), [3, 1, 2])
        self.assertEqual(list(paired(b, a)[96][2]), [1, 2, 3])
        self.assertEqual(ab[96][2][1], 2)

    def test_seed(self):
        ab = paired(panel([0], 400), panel([0], 144))
        for mode, expected in (
            ("scan-last", 12),
            ("scan", 28),
            ("scan-mean", 16),
            ("scan-max", 20),
        ):
            values = []
            replay([ab], [mode], observe=lambda i, t, s, p: values.append(s[0]))
            self.assertEqual(values, [expected])

    def test_decay(self):
        events = panel([0], 784) + [(step, 0, Counter([1])) for step in range(2, 129)]
        for mode, expected in (("scan-last", 31), ("scan-last-age", 3)):
            values = []
            replay(
                [events],
                [mode],
                decay_interval=32,
                observe=lambda i, t, s, p: values.append(s[0]),
            )
            self.assertEqual(values, [28, expected])


if __name__ == "__main__":
    unittest.main()
