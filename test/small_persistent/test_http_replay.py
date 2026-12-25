# SPDX-License-Identifier: Apache-2.0
"""S-V11. Check the heap replay against a direct scan on small asymmetric pools."""
from collections import Counter
import math
import random
import unittest

from retention_report import MX_BYTES, NV_BYTES
from vision_replay import Cache, POLICIES, prime, routes, summarize


class Replay(unittest.TestCase):
    def test_order_and_frequency(self):
        body = '00700600500400300200100000700900a00b00c00d00e00f'
        records = [f'sv11 {i} 1 {body}\n' for i in range(48)]
        decoded = routes(iter(records), 2)
        self.assertEqual(list(decoded[0]), [7, 6, 5, 4, 3, 2, 1, 0, 9, 10, 11, 12, 13, 14, 15])
        self.assertEqual(decoded[47][7], 2)
        for bad in ('', records[1], records[0].replace('0 1 ', '0 0 '),
                    records[0].replace('007', '006'), records[0].replace('007', '180'),
                    records[0].replace('007', '00x'), records[0][:-2]+'\n'):
            with self.assertRaises(ValueError):
                routes(iter([bad, *records[1:]]), 2)

    def test_startup_residency(self):
        def record(layer, n):
            return f'sv11 {layer} {int(n > 1)} ' + '000001002003004005006007'*n + '\n'
        rows = [record(l, n) for n in (2, 1) for l in range(48)]
        cache = Cache('default')
        prime(iter(rows), {'default': cache})
        self.assertEqual(cache.live.bit_count(), 48*8)
        self.assertEqual(cache.score[0], 4)
        self.assertEqual(cache.layer(0, Counter(range(8)), 1), (0, 0))
        with self.assertRaises(ValueError):
            prime(iter(rows[:-1]), {'default': Cache('default')})

    def test_threshold_and_stale_score(self):
        cache = Cache('absent-cap-3')
        cache.layer(0, Counter({0: 784, 1: 16}), 1024)
        cache.layer(0, Counter({1: 1}), 128)
        self.assertEqual(cache.score[:2], [3, 2])
        cache.score[2] = 30  # A nonresident key carries no credit on a prompt.
        cache.layer(0, Counter({2: 1}), 128)
        self.assertEqual(cache.score[2], 0)
        cache.layer(0, Counter({1: 1}), 127)
        self.assertEqual(cache.score[:3], [0, 0, 0])

    def test_capped_prior_outlives_current_pick(self):
        cache = Cache('absent-cap-3')
        cache.pools[0].size = 2
        cache.layer(0, Counter({0: 64}), 128)
        cache.layer(0, Counter({2: 1}), 128)
        cache.layer(1, Counter({0: 1}), 128)
        self.assertEqual((cache.zero_victims, cache.with_three), (1, 1))
        self.assertEqual(set(cache.pools[0].live), {0, 384})

    def test_summary_excludes_primers_and_stress(self):
        def row(cost):
            return dict(arm='repeat', totals={p: [2, 8, 1, cost if p == 'default' else 4]
                                             for p in POLICIES})
        rows = [{}, {}] + [r for _ in range(6) for r in (row(100), row(8), row(4))]
        result = summarize(rows + [dict(arm='stress')])['repeat']['absent-cap-0']
        self.assertEqual(result['prefix_decode_uploads'], 6)
        self.assertEqual(result['pair_bytes'], 6*24)
        self.assertEqual(result['delta_bytes_pct']['prefix_decode'], [-50]*3)
        with self.assertRaises(ValueError):
            summarize(rows[:-3])

    def test_against_slot_scan(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                self.compare_scan(policy)

    def compare_scan(self, policy):
        rng = random.Random(110)
        cache = Cache(policy)
        capacity = [13, 15, 11, 17]
        for pool, size in zip(cache.pools, capacity):
            pool.size = size
        slots = [{} for _ in capacity]
        scores = Counter()
        tick = 0
        for n in [128, 1, 1, 1, 32, 1, 1024, 1, 1, 1, 8192, 1]:
            for layer in (0, 1, 2, 3, 40, 41, 42, 43):
                base = 384*layer
                offset = 2 if layer >= 40 else 0
                uses = Counter({e: rng.randint(1, n) for e in rng.sample(range(16), 8)})
                resident = set(slots[offset]) | set(slots[offset+1])
                misses = 0
                for e in uses:
                    idx = offset+e % 2
                    pool = slots[idx]
                    k = base+e
                    if k not in pool:
                        misses += 1
                        if len(pool) == capacity[idx]:
                            victim = min((v for v in pool if v//384 != layer),
                                         key=lambda v: (scores[v], pool[v]))
                            del pool[victim]
                    tick += 1
                    pool[k] = tick
                    if n == 1:
                        scores[k] = min(31, scores[k]+4)
                if n > 1:
                    for e in range(384):
                        k = base+e
                        seed = min(28, 4*int(math.sqrt(uses[e])/4))
                        credit = scores[k]//2 if n >= 128 and k in resident else 0
                        scores[k] = max(seed, min(credit, POLICIES[policy][int(uses[e] > 0)]))
                self.assertEqual(cache.layer(layer, uses, n),
                                 (misses, misses*(MX_BYTES if offset else NV_BYTES)))
                for a, b in zip(slots, cache.pools):
                    self.assertEqual(a.keys(), b.live.keys())
                    self.assertLessEqual(len(b.heap), 3*b.size)
