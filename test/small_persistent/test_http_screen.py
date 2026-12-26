# SPDX-License-Identifier: Apache-2.0
"""Counterfactual cache tests with constrained pools and known victims."""
from collections import Counter
import unittest

from vision_screen import POLICIES, Screen, ZERO, chart_delta


class Screening(unittest.TestCase):
    def test_used_credit_limits(self):
        for name, scores in zip(POLICIES, [(0, 4), (8, 8), (3, 4), (0, 8), (8, 8), (0, 8)], strict=True):
            with self.subTest(name=name):
                cache = Screen(name)
                cache.forward([Counter({0: 256, 1: 256, 2: 256})], 128)
                cache.forward([Counter({0: 1, 1: 16})], 128)
                self.assertEqual(cache.score[:3], [*scores, 0])
                cache.forward([Counter({0: 1, 1: 1})], 127)
                self.assertEqual(cache.score[:3], [0, 0, 0])

    def test_four_use_boundary(self):
        cache = Screen('four-uses')
        cache.forward([Counter({0: 256, 1: 256})], 128)
        cache.forward([Counter({0: 3, 1: 4})], 128)
        self.assertEqual(cache.score[:2], [0, 8])

    def test_delay_changes_victim_and_keeps_survivor(self):
        def run(name):
            cache = Screen(name)
            cache.pools[0].size = 3
            cache.forward([Counter({0: 256, 4: 256})], 128)
            cache.forward([Counter({0: 1, 2: 1, 4: 1}), Counter({0: 1})], 128)
            return cache
        zero = run(ZERO)
        delayed = run('after-prefill')
        self.assertEqual(delayed.score[4], 8)
        self.assertNotIn(0, delayed.pools[0].live)
        delta = chart_delta(delayed, zero, 1 << 2)
        self.assertEqual(delta['lost'], [2])
        self.assertEqual(delta['inherited'], [[0, 1, 0, 8, False]])
        for cache in (zero, delayed):
            cache.forward([Counter({2: 1})], 1)
        self.assertEqual(zero.misses, {2})
        self.assertEqual(delayed.misses, set())

    def test_eviction_during_decode(self):
        cache = Screen('default')
        cache.pools[0].size = 1
        cache.forward([Counter(), Counter({2: 1})], 128)
        cache.forward([Counter({0: 1}), Counter({2: 1})], 1)
        self.assertEqual(cache.misses, {0, 386})
