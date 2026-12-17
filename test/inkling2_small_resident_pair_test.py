"""Small two-history residency diagnostic checks."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from inkling2_small_resident_pair import COUNTS, ResidentPair, summarize, timed
from inkling2_small_tc_pair import warm_rates


class ResidentTest(unittest.TestCase):
    def setUp(self):
        self.rows = [[l, list(range(8))*2, 0, 1, 0] for l in range(48)]
        self.owner = SimpleNamespace(expert_ram=object())
        self.caches = [SimpleNamespace(entries={}, hits=0, misses=0) for _ in range(2)]
        for cache in self.caches:
            def access(source, layer, e, *, held, cache=cache):
                self.assertEqual(len(held), 384)
                self.assertIs(cache, self.caches[e % 2])
                cache.entries[layer, e] = True
                cache.misses += 1
            cache.access = access

    def replay(self, step):
        path = Mock()
        path.read_text.return_value = json.dumps(dict(width=2, striped=True, routes=self.rows))
        return ResidentPair(path, 1, self.owner, self.caches, None, step)

    def test_prepare_once_per_distinct_key(self):
        def step(a, b):
            self.assertEqual(self.owner.resident_routes, self.rows)
            self.owner.resident_spans.extend([1]*48)
            for name, count in COUNTS.items():
                call = timed(name)(lambda value: value)
                for _ in range(count):
                    self.assertEqual(call(2), 2)
            for cache in self.caches:
                self.assertEqual(cache.misses, 192)
                cache.hits += 384
            return a, b

        replay = self.replay(step)
        self.assertEqual(replay(5, 6), (5, 6))
        self.assertFalse(hasattr(self.owner, "resident_routes"))
        self.assertEqual(len(replay.samples), 1)
        self.assertEqual(replay.breakdown[0].keys(), COUNTS.keys())
        with self.assertRaises(ValueError):
            replay(5, 6)

    def test_reject_incomplete_step_and_invalid_routes(self):
        with self.assertRaises(RuntimeError):
            self.replay(lambda a, b: (a, b))(0, 0)
        self.assertFalse(hasattr(self.owner, "resident_routes"))
        self.rows[0][1][0] = 384
        with self.assertRaises(ValueError):
            self.replay(None)

    def test_resident_summary_requires_full_control(self):
        lane = dict(tokens=[0, 2], logits_sha256="a", prefill_logits_sha256="b", tc_picks=[2, 2])
        run = dict(paired_steps=1, decode_tiles={}, remote_picks=8, swap_bytes=[0]*3,
                   lanes=[lane, lane], decode_seconds=1)
        control = dict(tc_interleave="stripe", generate=2, runs=[dict(run, continuation_trace=True)])
        panel = deepcopy(dict(control, diagnostic="future-picks-v1", runs=[dict(run, oracle_ns=[[5, 6, 3]])]))
        self.assertEqual(summarize(panel, control)[0]["mean_step_ms"], 6e-6)
        with self.assertRaisesRegex(ValueError, "future expert selections"):
            warm_rates(panel)
        for timings in ([], [[1, -2, 1]], [[1, 2, 3]], [[1, 10**9, 1]]):
            invalid = deepcopy(panel)
            invalid["runs"][0]["oracle_ns"] = timings
            with self.assertRaises(ValueError):
                summarize(invalid, control)
        run = panel["runs"][0]
        run["oracle_ns"] = [[5, 100, 3]]
        row = dict.fromkeys(COUNTS, 1)
        run["resident_callbacks_ns"] = [row]
        totals = summarize(panel, control)[0]["non_expert_ms"]
        self.assertAlmostEqual(sum(totals.values()), 97e-6)
        for spans in ([], [{}], [dict(row, head=0)], [dict(row, layer=100)]):
            run["resident_callbacks_ns"] = spans
            with self.assertRaisesRegex(ValueError, "attribution"):
                summarize(panel, control)
        run["resident_callbacks_ns"] = [row]
        panel["runs"][0]["lanes"][0]["logits_sha256"] = "c"
        with self.assertRaises(ValueError):
            summarize(panel, control)
