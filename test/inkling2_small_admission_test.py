"""Small cache replay must retain weights across score resets and protect active groups."""
from itertools import combinations, product
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_blocks import resident_bytes
from bound_small_turnover import floor
from replay_small_admission import Slots, panels, read_steps, run
from replay_small_placement import placement
from replay_small_turnover import phase, replay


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

    def test_independent_union_and_link_barrier(self):
        size = resident_bytes(0)
        caches = [Slots(10*size, "lru") for _ in range(2)]
        lanes = [[list(range(8))], [list(range(4, 12))]]
        counts = phase(caches, placement([])["stripe"], [lanes], 2, False)
        self.assertEqual(counts["requested_bytes"], 16*size)
        self.assertEqual(counts["distinct_bytes"], 12*size)
        self.assertEqual(counts["multiplicity"], {1: 8, 2: 4})
        self.assertEqual(counts["gpu0"] + counts["gpu1"], 12*size)
        self.assertEqual(counts["critical"], 6*size)
        self.assertEqual(counts["peer_bytes"], 10*4608*4)
        with self.assertRaises(ValueError):
            phase(caches, placement([])["stripe"], [lanes], 4, False)

    def test_turnover_keeps_residency_and_respects_layer_order(self):
        size = resident_bytes(0)
        layer = placement([])["layer"]
        rows = [list(range(8)), list(range(8))]
        panel = [(rows, [rows])]*8
        def visits(width):
            return list(replay(panel, layer, [8*size]*2, "lru", width, width))
        for width in (1, 2, 4):
            for r in visits(width):
                self.assertEqual(r["prefill"]["gpu0"], 64*size//width)
                self.assertEqual(r["decode"]["gpu0"], 64*size//width)
                self.assertEqual(r["decode"]["gpu1"], 0)
        hot = list(replay(panel, layer, [16*size]*2, "reset", 4, 4))
        self.assertEqual(hot[1]["prefill"]["critical"], 0)
        with self.assertRaises(ValueError):
            list(replay(panel[:3], layer, [16*size]*2, "reset", 4, 4))

    def test_fractional_bound_against_exhaustive_byte_caches(self):
        pages = ({0, 1}, {2}, {3, 4})
        # Enumerate every four-step schedule with a three-byte cache.
        def cost(groups):
            states = {frozenset(): 0}
            for group in groups:
                need = set().union(*(pages[k] for k in group))
                nxt = {}
                for state, total in states.items():
                    price = total + len(need - state)
                    for keep in combinations(state - need, min(len(state - need), 3-len(need))):
                        target = frozenset(need.union(keep))
                        nxt[target] = min(price, nxt.get(target, price))
                states = nxt
            return min(states.values())

        for groups in product(({0}, {1}, {2}, {0, 1}, {1, 2}), repeat=4):
            self.assertEqual(floor(groups, 3, lambda k: len(pages[k]))["empty"], cost(groups))
        with self.assertRaises(ValueError):
            floor([{0, 2}], 3, lambda k: len(pages[k]))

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
