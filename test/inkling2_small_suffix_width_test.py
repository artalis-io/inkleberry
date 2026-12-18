"""Causal multi-token lookup replay and expert footprint checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_consensus_width import draft, replay
from analyze_small_suffix_width import footprint, proposals, resident_bytes, schedule


class Width(unittest.TestCase):
    def test_overlap_uses_only_committed_prefix(self):
        for future in ([7, 7, 7], [9, 8, 7]):
            self.assertEqual(next(proposals([7]*4, [7, *future], 4)), (7, 7, 7))
        self.assertEqual(next(proposals([2, 1, 2, 1, 2], [1, 0], 4)), (2, 1, 2))

    def test_stop_at_first_mismatch_and_charge_tail(self):
        for n in range(4):
            tokens = [7]+[7]*n+[9]*(4-n)
            events, totals = schedule([7]*4, tokens, [1]*4, 4)
            self.assertEqual(events, [[7, n+1]]+[[-1, 1]]*(3-n))
            self.assertEqual(totals["scalar_s"], 3-n)
            self.assertEqual(totals["useful"], n+1)
            self.assertEqual(totals["steps"], 4)

    def test_ignore_unobserved_rejected_routes(self):
        size = sum(map(resident_bytes, range(48)))
        routes = [(layer, list(range(i, i+8))) for i in [8, 0, 0, 2, 2] for layer in range(48)]
        events = [[5, 1], [1, 4]]
        self.assertEqual(footprint(events, routes),
                         dict(serial=32*size, two_pairs=16*size, grouped=10*size, incremental=2*size))
        with self.assertRaises(ValueError):
            footprint(events, routes + routes)


class ConsensusWidth(unittest.TestCase):
    def test_tentative_overlap_and_conflict(self):
        self.assertEqual(list(draft([7, 7, 7], 4)), [7, 7, 7])
        self.assertEqual(list(draft([1, 2, 1, 2], 8)), [1, 2, 1, 2, 1, 2, 1])
        self.assertEqual(list(draft([1, 2, 0, 3, 1, 2, 0, 4, 1, 2], 4)), [0])
        self.assertEqual(list(draft([1, 2, 3] + [4]*8188 + [1, 2], 4)), [])

    def test_all_commit_lengths_preserve_pair_boundaries(self):
        for width in (4, 8):
            for advance in range(1, width+1):
                tokens = [7]*advance + list(range(10, 10+width+1-advance))
                events = [[7, 2]]*(advance//2) + [[7, 1]]*(advance % 2)
                events += [[-1, 1]]*(width-advance)
                run = dict(tokens=tokens, suffix_events=events, step_seconds=[1]*len(events))
                cost = replay([7, 7], run, width)
                self.assertEqual(cost["checks"], 1)
                self.assertEqual(cost["useful"], advance)
                self.assertEqual(cost["replaced_s"], (advance+1)//2)
                self.assertEqual(cost["unchanged_s"], width-advance)

    def test_short_tail_and_bad_pair(self):
        run = dict(tokens=[7]*4, suffix_events=[[7, 2], [-1, 1]], step_seconds=[2, 1])
        self.assertEqual(replay([7, 7], run, 4)["unchanged_s"], 3)
        run.update(tokens=[7]*5, suffix_events=[[7, 2], [8, 2]])
        with self.assertRaises(ValueError):
            replay([7, 7], run, 4)

    def test_rollout_matches_forward_index(self):
        from analyze_small_suffix import consensus_predictions
        from random import Random
        rng = Random(23)
        for size in (2, 4, 8, 32, 8192, 8193):
            prompt = [rng.randrange(5) for _ in range(size)]
            for current in range(5):
                ids = [current]
                for _ in range(7):
                    guess = list(consensus_predictions(prompt, ids+[0]))[-1]
                    if guess is None:
                        break
                    ids.append(guess)
                self.assertEqual(list(draft(prompt+[current], 8)), ids[1:])


class NativeConsensusChecks(unittest.TestCase):
    def test_equal_committed_intervals(self):
        from compare_small_quad import aligned_costs
        pair = dict(suffix_events=[[7, 2], [7, 1]], step_seconds=[3, 5])
        trial = dict(suffix_events=[[[7]*3, 3]], step_seconds=[6])
        self.assertEqual(aligned_costs([pair], [trial]),
                         {"width4_advance3": dict(calls=1, pair_s=8, trial_s=6)})
        for n in (1, 2, 4):
            trial["suffix_events"][0][1] = n
            with self.assertRaises(ValueError):
                aligned_costs([pair], [trial])

    def test_compare_every_rejection_depth(self):
        from compare_small_quad import validate
        for advance in range(1, 5):
            tokens = [7]*advance + list(range(10, 15-advance))
            events = [[[7]*3, advance]] + [[[], 1]]*(4-advance)
            run = dict(tokens=tokens, suffix_events=events, step_seconds=[1]*len(events))
            self.assertEqual(validate([7, 7], run)[f"width4_advance{advance}"], 1)
            events[0][0][-1] = 9
            with self.assertRaises(ValueError):
                validate([7, 7], run)

    def test_refuse_truncated_or_nonfinite(self):
        from compare_small_quad import validate
        for events, times in (([], []), ([[[], 1]], [float("nan")]), ([[[], 1]], [0]),
                              ([[[], 1]], []), ([[[], 2]], [1])):
            with self.assertRaises(ValueError):
                validate([], dict(tokens=[0, 0], suffix_events=events, step_seconds=times))


class CostHindsight(unittest.TestCase):
    def test_prefers_cheap_pairs_or_scalar(self):
        from analyze_small_cost import hindsight
        self.assertEqual(hindsight([7]*3, [7]*6, {1: 1, 2: 1.5, 4: 3.5}), {2: 2, 1: 1})
        self.assertEqual(hindsight([7]*3, [7]*5, {1: 1, 2: 3, 4: 5}), {1: 4})

    def test_corrected_and_partial_end(self):
        from analyze_small_cost import hindsight
        prices = {1: 1, 2: 1.8, 4: 2.5}
        self.assertEqual(hindsight([7]*3, [7, 7, 7, 8, 9], prices), {4: 1, 1: 1})
        self.assertEqual(hindsight([7]*3, [7, 7, 7, 7], prices), {2: 1, 1: 1})
        self.assertEqual(hindsight([], [1, 2, 3, 4, 5], prices), {1: 4})
