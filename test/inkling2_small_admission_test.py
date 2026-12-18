"""Small cache replay must retain weights across score resets and protect active groups."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_blocks import resident_bytes
from bound_small_turnover import floor
from bound_small_pinning import coverage, link_times, replay as pin_replay
from replay_small_admission import Slots, panels, read_steps, run
from replay_small_placement import placement
from replay_small_turnover import phase, replay
from summarize_small_upload import summarize, traffic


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
        solo = list(replay(panel[:3], layer, [16*size]*2, "reset", 1, 1, cohort_size=1))
        self.assertEqual([r["cohort"] for r in solo], [0, 1, 2])
        self.assertEqual([r["prefill"]["gpu0"] for r in solo], [16*size, 0, 0])
        self.assertEqual([r["decode"]["gpu0"] for r in solo], [0, 0, 0])
        hot = list(replay(panel, layer, [16*size]*2, "reset", 4, 4))
        self.assertEqual(hot[1]["prefill"]["critical"], 0)
        with self.assertRaises(ValueError):
            list(replay(panel[:3], layer, [16*size]*2, "reset", 4, 4))

    def test_static_pins_by_bytes_and_frequency(self):
        small, large = resident_bytes(0), resident_bytes(47)
        a, b = (0, 0), (47, 1)
        demand = Counter({a: 3, b: 2})
        training = Counter({b: 1})
        r = coverage({a}, training, demand, large)
        self.assertEqual(r["upload"], 3*small + 2*large)
        self.assertEqual(r["first"], 3*small)
        self.assertEqual(r["trained"], 2*large)
        self.assertEqual(r["upper"], 3*small + 2*(large-small))
        self.assertEqual(coverage(set(), training, demand, 0)["upper"], 0)
        with self.assertRaises(ValueError):
            coverage(set(), training, demand, -1)

    def test_link_overlap_only_within_a_layer(self):
        a, b = (0, 0), (0, 1)
        owners = placement([])["stripe"]
        gib = resident_bytes(0)/(1 << 30)
        together = link_times([[a, b], []], {a}, {a, b}, owners)
        separate = link_times([[a], [], [b]], {a}, {a, b}, owners)
        self.assertAlmostEqual(together["first"], gib/27.54)
        self.assertAlmostEqual(together["trained"], gib/53.55)
        self.assertAlmostEqual(separate["first"], gib/27.54 + gib/53.55)
        self.assertAlmostEqual(separate["pinned"], 2*together["pinned"])

    def test_pin_fit_keeps_host_banks_separate_and_excludes_training(self):
        size = resident_bytes(0)
        # One host bank, two GPU owners. Each prompt evicts the decode slots.
        panel = [([list(range(8))], [[list(range(8, 16))]])]*8
        pins, rows = pin_replay(panel, placement([])["stripe"], [4*size]*2,
                                "lru", 4, 8*size)
        self.assertEqual(len(rows), 2)
        self.assertEqual(pins["prefill"]["first"], 4*size)
        self.assertEqual(pins["prefill"]["trained"], 8*size)
        self.assertEqual(pins["decode"]["first"], 0)
        self.assertEqual(pins["decode"]["trained"], 0)
        self.assertEqual(pins["decode"]["upper"], 8*size)
        self.assertEqual(pins["decode"]["upload"], 8*size)
        with self.assertRaises(ValueError):
            pin_replay(panel[:4], placement([])["stripe"], [4*size]*2, "lru", 4, 0)

    def test_decode_upload_masks_and_sample(self):
        def masks():
            for i in range(6*127*48):
                yield f"{i} 1 7" if i in (0, 48) else f"{i} 0"
        n = resident_bytes(0)
        control = dict(first=2*n, trained=2*n, upload=2*n)
        sample, predicted = traffic(masks(), control)
        self.assertEqual(sample, [0, n, n, n])
        self.assertAlmostEqual(predicted[0], n / (1 << 30) / 27.54)
        self.assertAlmostEqual(predicted[1], n / (1 << 30) / 53.55)
        with self.assertRaises(ValueError):
            traffic(masks(), dict(control, upload=n))
        with self.assertRaises(ValueError):
            traffic(iter(["0 1 8"]), control)

    def test_decode_upload_timing_grid(self):
        rows = [(r, c, s, a, 99 if r < 0 else 4-a) for r in range(-1, 6)
                for c in range(6) for s in range(0, 127, 16) for a in range(4)]
        sample = [0, 1, 2, 3]
        result = summarize(rows, sample)
        self.assertEqual(result["pinned"]["positions_per_second"], 4)
        self.assertEqual(result["trained"]["vs_first"], [1.5]*3)
        for bad in (rows[1:], rows + rows[:1], rows[:-1] + [(5, 5, 112, 3, 0)]):
            with self.assertRaises(ValueError):
                summarize(bad, sample)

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
