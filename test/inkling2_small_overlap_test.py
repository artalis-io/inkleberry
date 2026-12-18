"""Small offline schedule checks, without a model or CUDA."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_overlap import simulate, reprice
from replay_small_stages import replay, resident_bytes


class Overlap(unittest.TestCase):
    def test_fifo_and_serial_dma(self):
        step = [(0, [1, 4, 1]), (1, [2]), (0, [1])]
        self.assertEqual(simulate([step], (2, 2)), (9, [[9]], [0, 0]))
        self.assertEqual(simulate([step]*2, (1, 1)), (15, [[13], [15]], [0, 0]))
        # Second upload waits for the first through t=5, then finishes at 9.
        elapsed, emitted, _ = simulate([step]*2, (2, 2))
        self.assertEqual((elapsed, emitted), (13, [[9], [13]]))
        self.assertEqual(simulate([step], (2, 2), extra=.25)[0], 10)
        for slots in ((0, 1), (2, 3), (2,)):
            with self.assertRaises(ValueError):
                simulate([step], slots)

    def test_slow_group_does_not_deadlock_blocked_heads(self):
        fast = [(0, [1]), (1, [1]), (0, [1])]
        slow = [(0, [1, 100, 1]), (1, [1]), (0, [1])]
        work = [fast*4, slow*4, fast*4, fast*4]
        _, out, _ = simulate(work, (2, 2), fair=True)
        for i in range(1, 4):
            self.assertGreater(min(row[i] for row in out), max(row[i-1] for row in out))

    def test_hold_until_resumption(self):
        shape = [[(2, 1), (1, 0)]]*2
        rows = {(i, 0): [(0, [i], []), (1, [i], [])] for i in range(2)}
        order = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)]
        seq, held = reprice(order, 0, shape, rows)
        self.assertEqual(held, [set(), {(0, 0)}, {(0, 1)}, set()])
        self.assertEqual([r[0] for r in seq], [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            reprice(order[:-1], 0, shape, rows)

    def test_missing_and_protected_slots(self):
        size = resident_bytes(0)
        stage = dict(start=[[0, 0], [0, 1]], payload=2*size, final=2*size,
                     visits=[(0, [2], []), (0, [0], [])])
        self.assertEqual(replay(stage, {}, reserved=[{(0, 0)}, set()])["upload"], size)
        self.assertEqual(replay(stage, {})["upload"], 2*size)
        for bad in ([], [{(0, 3)}, set()]):
            with self.assertRaises(ValueError):
                replay(stage, {}, reserved=bad)
