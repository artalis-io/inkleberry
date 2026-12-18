"""Fixed-byte solo transient-slot replay."""
from collections import OrderedDict
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_transient import Transient, screen, weight


class Slots(unittest.TestCase):
    def test_protect_hits_and_held_picks(self):
        old, new = (0, 0), (0, 2)
        entries = OrderedDict((k, (None, weight(k))) for k in (old, new))
        policy = Transient(0)
        policy.queues[0][old] = None
        policy.touch(new, entries, False)

        def victim(*held):
            return policy.victim(set(held), entries=entries, reuse_bytes=weight(new))

        self.assertEqual(victim(new), old)
        self.assertEqual(victim(), new)
        policy.touch(new, entries, False)
        self.assertEqual(victim(), old)
        self.assertEqual(policy.scores[new], 8)

    def test_reuse_preserves_evicted_scores(self):
        key = (0, 2)
        policy = Transient(0)
        policy.touch(key, [key], False)
        policy.forget(key)
        self.assertFalse(policy.slots)
        policy.touch(key, [key], False)
        self.assertFalse(policy.slots)
        self.assertEqual(policy.scores[key], 8)

    def test_no_upload_without_misses(self):
        trace = dict(width=1, striped=True, demand=[{}]*48,
                     initial=[[(l, e) for l in range(48) for e in range(g, 8, 2)] for g in range(2)],
                     routes=[(l, list(range(8))) for l in range(48)])
        for cutoff in (None, 31):
            self.assertEqual(screen(trace, cutoff), dict(steps=1, upload=0, fresh=0, reused=0))
        trace["routes"].pop()
        with self.assertRaises(ValueError):
            screen(trace, 0)
