"""Small cache replay must retain weights across score resets and protect active groups."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_blocks import resident_bytes
from replay_small_admission import Slots, panels, read_steps, run
from replay_small_placement import placement


class Admission(unittest.TestCase):
    def test_reset_preserves_recency_and_residency(self):
        size = resident_bytes(0)
        cache = Slots(2*size, "reset")
        cache.group(0, [0, 1, 0], False)
        cache.boundary()
        self.assertEqual(list(cache.order), [(0, 1), (0, 0)])
        self.assertEqual(cache.score.scores, {})
        self.assertEqual(cache.score.touches, 0)
        self.assertEqual(cache.score.victim(()), (0, 1))
        self.assertEqual(cache.score.victim((), True), (0, 0))
        self.assertEqual(cache.group(0, [2, 0], False), size)
        self.assertEqual(cache.group(0, [0, 2], False), 0)
        self.assertEqual(cache.used, 2*size)
        with self.assertRaises(ValueError):
            cache.group(0, [1, 2, 3], False)

    def test_prompt_windows_before_sharding(self):
        size = resident_bytes(0)
        caches = [Slots(10*size, "reset") for _ in range(2)]
        prompts = [[(0, list(range(8))*128)]]
        steps = [[[list(range(8)), list(range(2, 10))]]]
        r = run(caches, placement([])["stripe"], prompts+[[]], steps, [0, 1])
        self.assertEqual(r, dict(prefill=8*size, uploads=[2*size], critical=[size]))
        self.assertEqual(caches[0].score.scores[(0, 0)], 2+4)
        self.assertEqual(caches[0].score.scores[(0, 2)], 2+8)

    def test_disjoint_panels(self):
        for width in (1, 2, 4, 8):
            transitions = []
            for (phase, first), (_, second) in panels(width):
                if phase == "cold":
                    self.assertEqual(first, second)
                else:
                    self.assertTrue(set(first).isdisjoint(second))
                    transitions.extend(second)
            self.assertEqual(transitions, [] if width == 8 else [1, 3, 5, 7])

    def test_reject_incomplete_or_duplicate_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"routes.txt"
            for row in ("", "0 "+"0 "*64, "0 "+"0 1 2 3 4 5 6 7 "*8):
                path.write_text(row)
                with self.assertRaises(ValueError):
                    read_steps(path)
