"""Small stage-local demand replay must reconcile real bytes before modeling."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_stages import (RollingFrequency, account, analyze, dispatch_order, grouped_demand,
                                 recut, replay, resident_bytes, rotation_demand)


class Stages(unittest.TestCase):
    def setUp(self):
        # One shared route per layer. Start with one expert that will be
        # lost before first use, then force a second visit to every layer.
        self.size = resident_bytes(0)
        self.stage = dict(start=[(23, i) for i in range(8)], payload=8*self.size, final=8*self.size,
                          visits=[(l, list(range(8))*2, list(range(8))) for l in range(24)]*2)
        self.tier = dict(gpu=0, hits=384, misses=384, expert_upload_bytes=384*self.size,
                         mxfp8_upload_bytes=0)

    def test_expiry_keeps_prior_and_never_resurrects_evicted_keys(self):
        q = RollingFrequency(match_slots=True)
        a, b = (0, 0), (1, 0)
        entries = {a: None, b: None}
        q.scores[a] = 28
        q.queues[28][a] = None
        q.touch(a, entries, False)
        q.touch(a, entries, False)
        for _ in range(128 * 192 - 1):
            q.touch(b, entries, False)
        self.assertEqual(q.scores[a], 31)
        q.forget(a)
        del entries[a]
        q.touch(b, entries, False)
        self.assertEqual(q.scores[a], 28)
        self.assertEqual(q.counts[a], 0)
        self.assertEqual(len(q.recent), 128 * 192)
        self.assertEqual([k for queue in q.queues for k in queue], [b])
        with self.assertRaises(ValueError):
            q.touch(b, entries, True)

    def test_components_and_held_slots(self):
        observed = account(self.stage, 0, self.tier, 4)
        self.assertEqual(observed["lost_initial"], 8*self.size)
        self.assertEqual(observed["compulsory"], 184*self.size)
        self.assertEqual(observed["reload"], 192*self.size)
        self.assertEqual(observed["fixed_floor"], observed["uploaded"])
        self.assertEqual(replay(self.stage, {}), dict(upload=384*self.size, fresh=0))
        with self.assertRaisesRegex(ValueError, "Rolling history"):
            replay(self.stage, {}, rolling=True, resets={24})

    def test_capacity_limits(self):
        # The complete working set fits. Only first touches outside the
        # recorded initial set remain, or none with ideal preloading.
        room = 192*self.size
        stats = account(self.stage, 0, self.tier, 4, capacity=room)
        self.assertEqual(stats["fixed_at_cap"], 184*self.size)
        self.assertEqual(stats["ideal_at_cap"], 0)
        tight = account(self.stage, 0, self.tier, 4, capacity=self.stage["final"])
        self.assertEqual(tight["fixed_at_cap"], stats["fixed_floor"])
        self.assertEqual(tight["ideal_at_cap"], 376*self.size)
        with self.assertRaisesRegex(ValueError, "capacity"):
            account(self.stage, 0, self.tier, 4, capacity=self.stage["final"]-1)

    def test_group_only_matching_ordinals(self):
        # The first owner finishes two steps before the other starts.
        spans = [[[0, a, a+1], [1, a+1, a+2], [0, a+2, a+3],
                  [0, a+3, a+4], [1, a+4, a+5], [0, a+5, a+6]] for a in (0, 6)]
        visits = [(l, [e]*16, []) for e in (0, 1, 0, 1) for l in range(24)]
        stage = dict(self.stage, visits=visits)
        by_width = grouped_demand(stage, spans, 0, {})
        self.assertEqual(by_width["2"]["selected"], by_width["4"]["selected"])
        self.assertEqual(by_width["2"]["unique"], 96)
        self.assertEqual(by_width["4"]["operands"], 48*self.size)
        with self.assertRaises(ValueError):
            grouped_demand(stage, [spans[0]]*2, 0, {})
        with self.assertRaises(ValueError):
            grouped_demand(dict(stage, visits=visits[:-1]), spans, 0, {})
        with self.assertRaises(ValueError):
            grouped_demand(stage, [spans[0], spans[1][:-1]], 0, {})

    def test_cut_tracks_pair_identity_when_second_owner_reorders(self):
        # Pair zero arrives first on device zero but runs last on device one.
        spans = [[[0, 0, 1], [1, 3, 4], [0, 4, 5]],
                 [[0, 1, 2], [1, 2, 3], [0, 5, 6]]]
        stages = [dict(visits=[(l, [pair]*16, []) for pair in order
                               for l in range(24*g, 24*g+24)])
                  for g, order in enumerate(((0, 1), (1, 0)))]
        for cut in (23, 24, 25, 26):
            left, right = recut(stages, spans, cut)
            self.assertEqual(left, [(l, [pair]*16, None) for pair in (0, 1) for l in range(cut)])
            self.assertEqual(right, [(l, [pair]*16, None) for pair in (1, 0) for l in range(cut, 48)])
        for cut in (0, 48, False):
            with self.assertRaises(ValueError):
                list(recut(stages, spans, cut))
        stages[1]["visits"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete stage"):
            list(recut(stages, spans, 25))

    def test_pair_rotation_keeps_order_through_partial_turns(self):
        order = list(dispatch_order((0, 2, 1, 3), 5, 2, 3))
        self.assertEqual(order[:6], [(0, 0), (2, 0), (0, 1), (2, 1), (0, 2), (2, 2)])
        for p in range(4):
            self.assertEqual([step for pair, step in order if pair == p], list(range(5)))
        for args in (((1, 1), 2, 1, 1), ((0, 1), 2, 0, 1), ((0, 1), 2, 1, 0)):
            with self.assertRaises(ValueError):
                list(dispatch_order(*args))

    def test_pair_rotation_traffic_and_wait(self):
        spans = [[[0, a, a+1], [1, a+1, a+2], [0, a+2, a+3],
                  [0, a+4, a+5], [1, a+5, a+6], [0, a+6, a+7]] for a in (0, 1)]
        lanes = [dict(emissions=[0, a+3, a+7]) for a in (0, 1) for _ in range(2)]
        run = dict(stage_spans=spans, lanes=lanes, stage_trial="two-pair-pipeline-v1",
                   cache_trial="stage-local-sqrt7-match32", wall_seconds=8, decode_seconds=8)
        stages = []
        for g in range(2):
            layers = range(g*24, g*24+24)
            capacity = sum(resident_bytes(l) for l in layers) * 8
            visits = [(l, list(range(e, e+8))*2, []) for e in (0, 8, 0, 8) for l in layers]
            stages.append(dict(visits=visits, start=[], payload=0, final=capacity))
        trace = dict(gpus=stages, demand=[{} for _ in range(48)])
        fair, serial = rotation_demand(trace, run, 2, [1, 2])
        self.assertEqual((fair["max_skipped"], serial["max_skipped"]), (1, 2))
        for g, stage in enumerate(stages):
            self.assertEqual(fair["devices"][g], replay(stage, {}))
            # Pair 0 hits on its second pass. Its higher scores then
            # displace the new pair's entries, so pair 1 misses twice.
            self.assertEqual(fair["devices"][g]["upload"], 4 * stage["final"])
            self.assertEqual(serial["devices"][g]["upload"], 3 * stage["final"])
            self.assertEqual(serial["devices"][g]["reset"]["upload"], 2 * stage["final"])
        with self.assertRaisesRegex(ValueError, "Incomplete paired steps"):
            rotation_demand(trace, run, 3, [1])

    def test_invalid_captures(self):
        for key, value in (("gpu", 1), ("hits", 383), ("expert_upload_bytes", 0), ("mxfp8_upload_bytes", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                account(self.stage, 0, dict(self.tier, **{key: value}), 4)
        for visit in ((1, list(range(8))*2, []), (0, [0]*16, []),
                      (0, list(range(8))*2, []), (0, list(range(8))*2, [9])):
            with self.subTest(visit=visit), self.assertRaises(ValueError):
                account(dict(self.stage, visits=[visit]+self.stage["visits"][1:]), 0, self.tier, 4)

    def test_prompt_seed_and_counters(self):
        visits = [(l, list(range(8))*2, list(range(8))) for l in range(24, 48)]*2
        second = dict(self.stage, visits=visits, payload=8*resident_bytes(40), final=8*resident_bytes(40),
                      start=[(40, i) for i in range(8, 16)])
        mx = 8*8*2*resident_bytes(40)
        tier = dict(self.tier, gpu=1, mxfp8_upload_bytes=mx, expert_upload_bytes=256*self.size+mx)
        run = dict(lanes=[dict(tokens=[0, 1])]*4, cache_trial="stage-local-sqrt7-match32",
                   decode_expert_tiers=[self.tier, tier])
        trace = dict(demand=[{str(i): 4 for i in range(8)} for _ in range(48)],
                     gpus=[self.stage, second])
        prompts = [[1]]*4
        stats = analyze(trace, run, prompts, 2)
        self.assertEqual(stats["transitions"], 4)
        self.assertEqual(stats["stages"][1]["scale1"]["upload"], tier["expert_upload_bytes"])
        run["cache_trial"] += "-mean"
        self.assertEqual(analyze(trace, run, prompts, 2), stats)
        with self.assertRaises(ValueError):
            analyze(trace, dict(run, cache_trial="unknown"), prompts, 2)
        trace["demand"][5]["1"] += 1
        with self.assertRaises(ValueError):
            analyze(trace, run, prompts, 2)

    def test_variable_sizes_and_slot_matching(self):
        mx = resident_bytes(40)
        stage = dict(payload=mx+8*self.size, final=mx+8*self.size, start=[(40, 0)]+[(0, i) for i in range(8)],
                     visits=[(1, list(range(8))*2, list(range(8))),
                             (40, [0], [])])
        self.assertEqual(replay(stage, {}), dict(upload=8*self.size, fresh=0))
        with self.assertRaises(RuntimeError):
            replay(dict(stage, start=[(0, 0)]), {})


if __name__ == "__main__":
    unittest.main()
