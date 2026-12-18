"""Small suffix verification. Check publication and rollback at the target boundary."""
from pathlib import Path
import random
import sys
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_suffix import SuffixTarget
from analyze_small_suffix import consensus_predictions


@unittest.skipUnless(shutil.which("cc"), "C compiler required")
class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = str(Path(tmp.name) / "suffix.so")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC",
                        "-shared", Path(__file__).with_name("inkling2_small_suffix.c"),
                        "-o", cls.lib], check=True)

    def setUp(self):
        self.host = SimpleNamespace(ifn_small_text_verify_capacity=lambda: 32768)
        self.device = SimpleNamespace(lib=SimpleNamespace(ifn_small_cuda_verify_capacity=lambda: 32768))
        self.prompt = [1, 2, 3, 4, 0, 1, 2, 3]
        self.target = SuffixTarget(self.lib, self.host, [self.device]*2, self.prompt, 8)
        self.commits = []

    def advance(self, anchor, remaining, scores, eos=()):
        def evaluate(pair):
            self.assertEqual(pair, [anchor, 0])
            return scores

        return self.target.advance(anchor, remaining, eos, lambda token, predict: 7,
                                   evaluate, lambda *args: self.commits.append(args))

    def test_consensus_proposals(self):
        def guess(ids):
            t = SuffixTarget(self.lib, self.host, [self.device]*2, ids, 4, consensus=True)
            return t.propose(t.history, len(ids))

        self.assertEqual(guess([1, 2]), -1)
        self.assertEqual(guess([0, 0, 0]), 0)
        self.assertEqual(guess([1, 2, 0, 1, 2, 3, 1, 2]), -1)
        self.assertEqual(guess([1, 2, 0, 1, 2, 3, 7, 1, 2, 9, 7, 1, 2]), 9)
        self.assertEqual(guess([1, 2, 0] + [4]*8187 + [1, 2]), 0)
        self.assertEqual(guess([1, 2, 0] + [4]*8188 + [1, 2]), -1)
        self.assertEqual(guess([7] + [4]*16 + [8] + [4]*16 + [9, 7] + [4]*16), -1)
        with self.assertRaisesRegex(ValueError, "one suffix"):
            SuffixTarget(self.lib, self.host, [self.device]*2, [], 4, consensus=True, adaptive=True)

    def test_consensus_against_forward_index(self):
        rng = random.Random(20261218)
        for alphabet in (2, 8, 1024):
            prompt = [rng.randrange(alphabet) for _ in range(8170)]
            tokens = [rng.randrange(alphabet) for _ in range(65)]
            target = SuffixTarget(self.lib, self.host, [self.device]*2, prompt, len(tokens), consensus=True)
            for i, value in enumerate(consensus_predictions(prompt, tokens)):
                pos = len(prompt) + i
                target.history[pos] = tokens[i]
                self.assertEqual(target.propose(target.history, pos + 1), -1 if value is None else value)

    def test_consensus_reject_and_recover(self):
        self.target = SuffixTarget(self.lib, self.host, [self.device]*2, [1, 2, 0, 1], 4, consensus=True)
        self.assertEqual(self.advance(2, 3, [5, 6]), [5])
        self.assertEqual(self.advance(5, 2, None), [7])
        self.assertEqual(self.target.events, [[0, 1], [-1, 1]])
        self.assertEqual(self.commits, [(6, 5, 1), (6, 6, 0)])

    def test_match_and_next_anchor(self):
        self.assertEqual(self.advance(4, 7, [0, 6]), [0, 6])
        self.assertEqual(self.advance(6, 5, None), [7])
        self.assertEqual(self.commits, [(10, 10, 2), (11, 11, 0)])
        self.assertEqual(self.target.history[8:11], [4, 0, 6])

    def test_reject_then_scalar(self):
        self.assertEqual(self.advance(4, 7, [5, 6]), [5])
        self.assertEqual(self.advance(5, 6, None), [7])
        self.assertEqual(self.target.history[8:10], [4, 5])
        self.assertEqual(self.commits, [(10, 9, 1), (10, 10, 0)])

    def test_matching_stop_does_not_publish_bonus(self):
        self.assertEqual(self.advance(4, 7, [0, 8], [0]), [0])
        self.assertEqual(self.commits, [(10, 9, 1)])

    def test_single_tail(self):
        self.assertEqual(self.advance(4, 1, None), [7])
        self.assertEqual(self.commits, [(9, 9, 0)])

    def test_no_publication_on_commit_error(self):
        def fail(*args):
            raise RuntimeError("stage failed")

        with self.assertRaises(RuntimeError):
            self.target.advance(4, 7, [], None, lambda pair: [0, 7], fail)
        self.assertEqual(self.target.events, [])
        self.assertEqual(self.target.position, 8)

    def test_adaptive_observes_scalar_and_interior_tokens(self):
        target = SuffixTarget(self.lib, self.host, [self.device]*2, [0]*5, 64, adaptive=True)
        for _ in range(16):
            target.advance(0, 10, [], lambda *args: 0, None, lambda *args: None)
        self.assertEqual(target.events, [[-1, 1]]*16)
        target.advance(0, 10, [], None, lambda pair: [0, 1], lambda *args: None)
        self.assertEqual(target.events[-1], [0, 2])
        self.assertEqual(list(target.recent), [True]*15 + [False])

    def test_adaptive_threshold_and_recovery(self):
        target = SuffixTarget(self.lib, self.host, [self.device]*2, [0]*5, 64, adaptive=True)
        target.recent.extend([False]*3 + [True]*13)
        target.advance(0, 4, [], lambda *args: 0, None, lambda *args: None)
        self.assertEqual(target.events[-1], [-1, 1])
        target.advance(0, 3, [], None, lambda pair: [1, 2], lambda *args: None)
        self.assertEqual(target.events[-1], [0, 1])
        self.assertEqual(list(target.recent), [False] + [True]*14 + [False])
        before = list(target.recent)
        def fail(*args):
            raise RuntimeError("abort")
        with self.assertRaises(RuntimeError):
            target.advance(1, 2, [], lambda *args: 0, None, fail)
        self.assertEqual(list(target.recent), before)

    def test_refuse_short_rewind(self):
        short = SimpleNamespace(lib=SimpleNamespace(ifn_small_cuda_verify_capacity=lambda: 2048))
        with self.assertRaises(ValueError):
            SuffixTarget(self.lib, self.host, [self.device, short], self.prompt, 8)

    def test_quad_rewind_and_recovery(self):
        for advance in range(1, 5):
            target = SuffixTarget(self.lib, self.host, [self.device]*2, [7, 7], 10, consensus=True, quad=True)
            commits = []
            def evaluate(inputs):
                self.assertEqual(inputs, [7]*4)
                return [7]*(advance-1) + [9]*(5-advance)
            output = target.advance(7, 9, [], None, evaluate, lambda *args: commits.append(args))
            self.assertEqual(output, [7]*(advance-1) + [9])
            self.assertEqual(commits, [(6, 2+advance, advance)])
            self.assertEqual(target.advance(9, 9-advance, [], lambda *args: 5, None,
                                            lambda *args: commits.append(args)), [5])
            self.assertEqual(target.events, [[[7]*3, advance], [[], 1]])

    def test_quad_tail_and_eos(self):
        for remaining in (1, 2, 3, 4):
            target = SuffixTarget(self.lib, self.host, [self.device]*2, [0, 0], 5, consensus=True, quad=True)
            self.assertEqual(target.advance(0, remaining, [0], lambda *args: 0, lambda ids: ids,
                                            lambda *args: self.commits.append(args)), [0])
            self.assertEqual(self.commits[-1], (2 + (2 if remaining == 3 else remaining), 3,
                                                int(remaining > 1)))

    def test_quad_abstains_on_later_conflict(self):
        target = SuffixTarget(self.lib, self.host, [self.device]*2, [1, 2, 0, 3, 1, 2, 0, 4, 1], 6,
                              consensus=True, quad=True)
        self.assertEqual(target.advance(2, 5, [], None, lambda ids: [0, 8],
                                        lambda *args: self.commits.append(args)), [0, 8])
        self.assertEqual(self.commits, [(11, 11, 2)])
        self.assertEqual(target.events, [[[0], 2]])

    def test_auto_width_scores_only_committed_prefixes(self):
        from compare_small_quad import validate
        target = SuffixTarget(self.lib, self.host, [self.device]*2, [7, 7], 64,
                              consensus=True, quad=True, auto_width=True)
        for _ in range(8):
            target.advance(7, 64, [], None, lambda ids: ids, lambda *args: None)
        self.assertEqual(target.events, [[[7], 2]]*8)
        self.assertEqual(list(target.width_history), [True]*16)
        with self.assertRaises(RuntimeError):
            target.advance(7, 8, [], None, lambda ids: [8]*4,
                           lambda *args: (_ for _ in ()).throw(RuntimeError()))
        self.assertEqual(list(target.width_history), [True]*16)
        target.advance(7, 8, [], None, lambda ids: [7, 8, 8, 8], lambda *args: None)
        self.assertEqual(target.events[-1], [[7]*3, 2])
        self.assertEqual(list(target.width_history), [True]*15+[False])
        run = dict(tokens=[7]*18+[8, 9, 10], suffix_events=target.events+[[[], 1], [[], 1]],
                   step_seconds=[1]*11)
        self.assertEqual(validate([7, 7], run, auto_width=True)["calls4"], 1)
        with self.assertRaises(ValueError):
            validate([7, 7], run)

    def test_auto_width_threshold_and_reset(self):
        for misses, width in ((2, 2), (1, 4)):
            target = SuffixTarget(self.lib, self.host, [self.device]*2, [7, 7], 64,
                                  consensus=True, quad=True, auto_width=True)
            self.assertFalse(target.width_history)
            target.width_history.extend([True]*(16-misses)+[False]*misses)
            target.advance(7, 4, [], None, lambda ids: ids, lambda *args: None)
            self.assertEqual(target.events[-1], [[7]*(width-1), width])
        with self.assertRaises(ValueError):
            SuffixTarget(self.lib, self.host, [self.device]*2, [7, 7], 64, auto_width=True)

    def test_cost_shadow_predictions_and_scalar_recovery(self):
        from inkling2_small_suffix_cost import SuffixCost
        cost = SuffixCost()
        for _ in range(16):
            cost.observe([7, 7, 7], 1, [9], .028, 0)
        self.assertEqual(cost.choose([7, 7, 7]), 1)
        self.assertFalse(cost.attempts[1])
        for _ in range(40):
            cost.observe([7, 7, 7], 1, [7], .028, 0)
        self.assertEqual(cost.choose([7, 7, 7]), 4)
        cost.observe([7, 7, 7], 4, [7]*4, .110, 0)
        self.assertEqual(cost.choose([7, 7, 7]), 2)
        for _ in range(16):
            cost.observe([7, 7, 7], 2, [7, 7], .041, 0)
        self.assertEqual(cost.choose([7, 7, 7]), 4)
        for _ in range(32):
            cost.observe([7, 7, 7], 1, [7], .049, 2**30)
        self.assertNotEqual(cost.choose([7, 7, 7]), 4)

    def test_cost_schedule_replay(self):
        from compare_small_quad import validate
        target = SuffixTarget(self.lib, self.host, [self.device]*2, [7, 7], 65,
                              consensus=True, quad=True, cost_width=True)
        tokens = [7]
        while len(tokens) < 65:
            emitted = target.advance(7, 65-len(tokens), [], lambda *args: 7, lambda ids: ids,
                                     lambda *args: None)
            width = len(emitted)
            tokens.extend(emitted)
            dt = target.cost.base_ms[width]/1000
            target.cost.observe(target.offered, width, emitted, dt, 0)
            target.observed.append(dt)
        steps = len(target.events)
        run = dict(tokens=tokens, suffix_events=target.events, step_seconds=[.1]*steps,
                   cost_seconds=target.observed, cost_uploads=[0]*steps,
                   decode_expert_tiers=[dict(expert_upload_bytes=0)])
        self.assertGreater(validate([7, 7], run, cost_width=True)["calls4"], 0)
        run["cost_uploads"][0] = 1
        with self.assertRaises(ValueError):
            validate([7, 7], run, cost_width=True)
        run["cost_uploads"][0] = 0
        run["cost_seconds"][0] = .2
        with self.assertRaises(ValueError):
            validate([7, 7], run, cost_width=True)
