# SPDX-License-Identifier: Apache-2.0
"""Cache loss accounting on synthetic traces. No CUDA or weights required."""
from collections import Counter
import unittest

from http_retention import ARMS, ORDER, schedule
from retention_report import NV_BYTES, WIDTH, analyze, attribute, steps, summarize


class Retention(unittest.TestCase):
    def test_trial_balance(self):
        blocks = [ORDER[i:i+6] for i in range(0, len(ORDER), 6)]
        for position in zip(*blocks):
            self.assertCountEqual(position, ARMS.keys())
        pairs = Counter(pair for block in blocks for pair in zip(block, block[1:]))
        self.assertEqual(len(pairs), 30)
        self.assertEqual(set(pairs.values()), {1})

    def test_eviction_during_probe(self):
        # A prefill miss displaces a resident decode key. The second
        # transfer is additional traffic despite being the key's first use.
        shared = (1 << 383) - 1
        first = shared | (1 << 384)
        second = shared | (1 << 383)
        group = [(first, first, 25, 100, 1, NV_BYTES, 7),
                 (second, second, 1, 50, 1, NV_BYTES, 9)]
        phases, used, live = attribute(group, second)
        self.assertEqual(used.bit_count(), 385)
        self.assertEqual(live, second)
        self.assertEqual(phases['prefill']['missing'], 1)
        self.assertEqual(phases['decode']['missing'], 0)
        self.assertEqual(phases['decode']['uploads'], 1)

    def test_invalid_traffic(self):
        for bad in [(1, 1, 25, 10, 0, 0, 7), (1, 2, 25, 10, 1, NV_BYTES, 7),
                    (1, 1, 25, 10, 1, NV_BYTES+1, 7)]:
            with self.assertRaises(ValueError):
                attribute([bad], 0)

    def test_balanced_replays(self):
        def capture():
            mask = format((1 << 384) - 1, f'0{WIDTH//4}x')
            for _, n, m in schedule():
                for step in range(m):
                    yield f'sv6 {mask} {mask}'
                    yield f'sv5 {1 if step else n} 17 0 0 7'

        rows = analyze(capture())
        summary = summarize(rows)
        self.assertEqual(len(summary), 6)
        self.assertEqual(summary['logo']['retained']['low'], 384)
        self.assertEqual(summary['routes']['decode']['ns']['median'], 31*17)
        self.assertEqual(summary['dispatch']['prefill']['penalty_ns']['high'], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_incomplete_capture(self):
        mask = '0' * (WIDTH//4)
        snapshot = f'sv6 {mask} {mask}'
        for lines in ([snapshot], [snapshot, snapshot], ['sv5 25 100 0 0 7'], ['sv6 0 0']):
            with self.assertRaises(ValueError):
                list(steps(lines))
