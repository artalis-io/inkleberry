# SPDX-License-Identifier: Apache-2.0
"""Small, synthetic cache traces for S-V9 accounting."""
import unittest

from displacement import compare, partition, reuse
from retention_report import MX_BYTES, NV_BYTES


def step(demand, resident, uploads=0, size=None):
    return demand, resident, 1, 100, uploads, uploads*NV_BYTES if size is None else size, 1


class Displacement(unittest.TestCase):
    def test_first_use_later_eviction_and_intra_step(self):
        # Bit 1 is absent at entry. Bit 0 disappears before first use.
        # Bit 2 is live at step entry but needs an upload within that step.
        rows = [step(5, 5), step(2, 6, 1), step(5, 5, 2), step(2, 6, 1)]
        stats, used = partition(rows)
        self.assertEqual(used, 7)
        self.assertEqual([stats[k] for k in ('initial', 'later', 'within', 'uploads')],
                         [1, 2, 1, 4])
        self.assertEqual(stats['initial_bytes'], NV_BYTES)

    def test_same_count_different_payload(self):
        mx = 1 << (40*384)
        control = [step(mx | 1, mx | 4), step(mx | 1, 1, 1)]
        trial = [step(mx | 1, 1 | 2), step(mx | 1, mx, 1, MX_BYTES)]
        result = compare(control, trial, 3)
        self.assertEqual(result['lost']['prompt_only'], 1)
        self.assertEqual(result['lost']['layers'][40], 1)
        self.assertEqual(result['saved']['both'], 1)
        self.assertEqual(result['unused_saved']['primer_only'], 1)
        self.assertEqual(result['unused_lost']['neither'], 1)
        self.assertEqual(result['candidate']['initial_bytes'], MX_BYTES)
        self.assertEqual(result['control']['initial_bytes'], NV_BYTES)

    def test_follow_up_must_use_surviving_idle_entries(self):
        # Exclude an immediate hit, an evicted key and a surviving unused key.
        result = reuse(15, 1, 11, 13)
        self.assertEqual(result, dict(idle=3, survived=2, needed=1, needed_bytes=NV_BYTES))

    def test_incomplete_or_incomparable(self):
        rows = [step(1, 1), step(2, 2, 1)]
        for trial in (rows[:1], [rows[0], step(4, 4, 1)], [rows[0], step(2, 2, 0)],
                      [rows[0], step(2, 2, 1, 0)], [rows[0], rows[1][:-1]+(2,)]):
            with self.assertRaises(ValueError):
                compare(rows, trial, 1)
