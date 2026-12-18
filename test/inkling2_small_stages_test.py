"""Small stage-local demand replay must reconcile real bytes before modeling."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from small_cohort_order import partners, partition, qualified_panel, quartet_costs, quartet_schedule, rotation, screen
from replay_small_footprint import credits
from replay_small_repeat import BLOCK, RepeatFrequency, ReuseRank, train
from replay_small_stages import (RollingFrequency, account, analyze, dispatch_order, grouped_demand, handoff,
                                 pooled_demand, popularity, recut, replay, resident_bytes, rotation_demand, temporal_demand)


class Cohorts(unittest.TestCase):
    def test_quartet_schedule_uses_completed_steps_and_expires_old_costs(self):
        rows = [dict(a=3, b=1), dict(a=2, b=2), dict(a=1, b=2), dict(a=5, b=1)]
        self.assertEqual(list(quartet_schedule(rows, "a", 2)), ["a", "b", "b", "a"])
        self.assertEqual(list(quartet_schedule(rows, "a", 3)), ["a", "b", "b", "b"])
        with self.assertRaises(ValueError):
            list(quartet_schedule(rows, "a", 0))

    def test_quartet_sweep_prices_three_shared_picks_as_two_tiles(self):
        from unittest.mock import patch
        lanes = [[(layer, [int(i >= 3)]) for layer in range(48)] for i in range(8)]
        trace = dict(gpus=[dict(start=[], payload=0, final=2**32) for _ in range(2)])
        with patch("small_cohort_order.lane_routes", return_value=lanes), \
                patch("replay_small_stages.pair_inputs", return_value=(4, None, [{}, {}])):
            report = quartet_costs([[i] for i in range(8)], trace, {}, 1)
        # 0001 uses a pair, two singles. 1111 uses one quad.
        size = sum(map(resident_bytes, range(48)))
        self.assertEqual(report["arms"]["fifo"]["operands"], 4*size)
        self.assertEqual(sum(report["arms"]["fifo"]["upload"]), 2*size)
        self.assertEqual(report["arms"]["recent1"]["changes"], 0)

    def test_pairing_keeps_fifo_ties_and_counts_repeated_tokens(self):
        self.assertEqual(partners([[1]] * 4), (0, 1, 2, 3))
        self.assertEqual(partners([[1, 1], [1, 2], [1, 1], [1, 2]]), (0, 2, 1, 3))
        self.assertEqual(partners([[1], [2], [2], [1]]), (0, 3, 1, 2))
        for bad in ([[1]] * 3, [[1]] * 3 + [[]]):
            with self.assertRaises(ValueError):
                partners(bad)

    def test_fifo_ties_and_bounded_bypass(self):
        self.assertEqual(partition([[i] for i in range(8)]), tuple(range(8)))
        block = [[i % 2, i + 2] for i in range(8)]
        order = rotation([[9]] * 4 + block * 2)
        self.assertEqual(order[:4], list(range(4)))
        for start in (4, 12):
            self.assertEqual(order[start:start+8], [start + i for i in (0, 2, 4, 6, 1, 3, 5, 7)])
        for bad in (block, block + [[1]] * 5, block + [[1]] * 3 + [[]]):
            with self.assertRaises(ValueError):
                rotation(bad)

    def test_queue_time_tracks_original_request(self):
        from unittest.mock import patch
        prompts = [[i] for i in range(4)] + [[i % 2, i + 10] for i in range(8)]
        serial = dict(prompts=prompts, runs=list(range(12)))
        order = rotation(prompts)
        panel = dict(prompts=[prompts[i] for i in order], generate=3, runs=[])
        for first in range(0, 12, 4):
            panel["runs"].append(dict(wall_seconds=10, decode_seconds=8,
                                      decode_expert_tiers=[dict(expert_upload_bytes=8 << 20)],
                                      lanes=[dict(ttft=i / 10) for i in order[first:first+4]]))
        with patch("inkling2_small_tc_pair.pipeline_summary", return_value={}) as check:
            report = qualified_panel(serial, panel, True)
            self.assertEqual(check.call_args.args[0]["runs"], order)
            self.assertEqual(report["queued_ttft"], [0.4, 10.5, 0.6, 10.7, 0.8, 10.9, 1, 11.1])
            self.assertEqual(report["windows"], [dict(seconds=20, decode_tps=1, upload_mib=1)])
            with self.assertRaises(ValueError):
                qualified_panel(serial, panel, False)

    def test_wave_gaps_track_identity_and_require_consistent_reset(self):
        from unittest.mock import patch
        prompts = [[i] for i in range(8)] + [[i % 2, i + 10] for i in range(8)]
        order = rotation(prompts, warmup=8)
        self.assertEqual(order, list(range(8)) + [8, 10, 12, 14, 9, 11, 13, 15])
        serial = dict(prompts=prompts, runs=list(range(16)))
        panel = dict(prompts=[prompts[i] for i in order], generate=3,
                     runs=[dict(wave_reset=True, decode_wave_steps=2) for _ in range(2)])
        metrics = dict.fromkeys(("ttft", "second_token", "last_token", "first_gap_ms"), order[8:])
        with patch("inkling2_small_tc_pair.pipeline_summary", return_value=metrics) as check:
            report = qualified_panel(serial, panel, True, waves=True, reset=True)
            self.assertEqual(check.call_args.args[0]["runs"], order)
            self.assertEqual(report["original_first_gap_ms"], list(range(8, 16)))
            with self.assertRaises(ValueError):
                qualified_panel(serial, panel, True, waves=True)
            panel["runs"][0]["decode_wave_steps"] = 1
            with self.assertRaises(ValueError):
                qualified_panel(serial, panel, True, waves=True, reset=True)

    def test_static_shared_visits_and_tier_sizes(self):
        nv, mx = resident_bytes(0), resident_bytes(40)
        # Each pair in the grouped order shares one expert in each stage.
        prompts = [[i % 2] for i in range(8)]
        lanes = [[(0, p), (40, p)] for p in prompts]
        r = screen(prompts, lanes, (nv, 0))
        self.assertEqual(r["grouped"], [0, 4 * mx])
        self.assertEqual(r["fifo"], [4 * nv, 8 * mx])
        self.assertEqual(r["rank"], 1)
        for bad in (lanes[:-1], [lanes[0][1:]] + lanes[1:], [[(1, [0]), (40, [0])]] + lanes[1:]):
            with self.assertRaises(ValueError):
                screen(prompts, bad, (nv, mx))


class Stages(unittest.TestCase):
    def setUp(self):
        # One shared route per layer. Start with one expert that will be
        # lost before first use, then force a second visit to every layer.
        self.size = resident_bytes(0)
        self.stage = dict(start=[(23, i) for i in range(8)], payload=8*self.size, final=8*self.size,
                          visits=[(l, list(range(8))*2, list(range(8))) for l in range(24)]*2)
        self.tier = dict(gpu=0, hits=384, misses=384, expert_upload_bytes=384*self.size,
                         mxfp8_upload_bytes=0)

    def test_popularity_protects_union_and_counts_shared_bank_once(self):
        stage = dict(self.stage, start=[(0, i) for i in range(8)])
        for mode in ("forecast", "total", "remaining"):
            self.assertEqual(popularity(stage, {}, mode=mode), 47 * 8 * self.size)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                popularity(dict(stage, final=7*self.size), {}, mode=mode)

    def test_popularity_forecast_matches_explicit_decay_across_rescaling(self):
        # Two complete rounds around the 512-transition renormalization.
        # Only one layer is active here, with duplicate and distinct picks.
        stage = dict(start=[(0, 0), (0, 1)], payload=2*self.size, final=2*self.size, visits=[])
        prior = {(0, 0): 2, (0, 1): 3}
        scores = dict(prior)
        live = list(prior)
        misses = 0
        for i in range(520):
            picks = [i % 5, i % 5 if i % 7 else (i+1) % 5]
            stage["visits"].append((0, picks, []))
            stage["visits"].extend((l, [], []) for l in range(1, 24))
            if i:
                scores = {k: v * 2 ** (-2/32) for k, v in scores.items()}
            keys = [(0, e) for e in dict.fromkeys(picks)]
            for k in keys:
                if k in live:
                    live.remove(k)
                else:
                    misses += 1
            while len(live) + len(keys) > 2:
                live.remove(min(live, key=scores.get))
            live.extend(keys)
            for k in keys:
                scores[k] = scores.get(k, 0) + 1
        self.assertEqual(popularity(stage, prior, mode="forecast", horizon=32), misses*self.size)
        self.assertEqual(prior, {(0, 0): 2, (0, 1): 3})

    def test_initial_placement_prices_peer_and_host_separately(self):
        stage = dict(start=[[0, 3], [0, 0]], payload=2*self.size, final=2*self.size,
                     visits=[(0, [0, 1], [])] + [(i, [], []) for i in range(1, 24)])
        scores = {(0, i): n for i, n in enumerate((5, 6, 9, 2))}
        arms = handoff(stage, scores, {}, [[0, 1]], 4)
        self.assertEqual(arms["recorded"]["uploads"], {2: self.size})
        self.assertEqual(arms["peer"]["uploads"], {2: 0})
        self.assertEqual(arms["peer"]["peer_bytes"], self.size)
        self.assertEqual(arms["peer"]["host_bytes"], 0)
        self.assertEqual(arms["prompt"]["uploads"], {2: self.size})
        self.assertEqual(arms["prompt"]["peer_bytes"], self.size)
        self.assertEqual(arms["prompt"]["host_bytes"], self.size)
        self.assertEqual(arms["future"]["uploads"], {2: 0})
        self.assertTrue(all(row["retained"] == stage["payload"] for row in arms.values()))

    def test_replacement_retains_unscored_local_banks(self):
        stage = dict(start=[[0, 0], [24, 1]], payload=2*self.size, final=2*self.size,
                     visits=[(0, [0, 1], [])] + [(i, [], []) for i in range(1, 24)])
        row = handoff(stage, {(0, 1): 5, (0, 2): 4}, {}, [], 4)["replace"]
        self.assertEqual(row["host_bytes"], self.size)
        self.assertEqual(row["uploads"], {2: 0})
        self.assertEqual(row["retained"], 2*self.size)

    def test_packed_residency_and_miss_cost(self):
        stage = dict(start=[(0, 0)], payload=self.size, final=self.size,
                     visits=[(0, [1], []), (0, [0], [])])
        self.assertEqual(replay(stage, {})["upload"], 2*self.size)
        self.assertEqual(replay(stage, {}, bank_size=lambda l: self.size//2)["upload"], self.size//2)
        with self.assertRaisesRegex(ValueError, "exceed"):
            replay(stage, {}, bank_size=lambda l: self.size+1)

    def test_oracle_retention_only_protects_future_picks(self):
        # A miss for bank 3 would evict 0, needed twice next dispatch.
        stage = dict(start=[(0, i) for i in range(3)], payload=3*self.size, final=3*self.size,
                     visits=[(0, [3], [])] + [(i, [], []) for i in range(1, 24)] + [(0, [0, 0], [])])
        self.assertEqual(replay(stage, {})["upload"], 2*self.size)
        self.assertEqual(replay(stage, {}, ahead=1)["upload"], self.size)
        # When future protection could cover every slot, current picks win.
        stage["visits"][-1] = (0, [0, 1, 2], [])
        self.assertEqual(replay(stage, {}, ahead=1)["upload"], 2*self.size)

    def test_oracle_total_and_remaining_are_distinct(self):
        # Bank 0 has many past uses but no remaining demand after the switch.
        stage = dict(start=[(0, i) for i in range(2)], payload=2*self.size, final=2*self.size,
                     visits=[(0, [0, 0], [])]*4 + [(0, [2], []), (0, [1], [])])
        self.assertEqual(popularity(stage, {}, mode="total"), 2*self.size)
        self.assertEqual(popularity(stage, {}, mode="remaining"), self.size)

    def test_decode_footprint_counts_workspaces_per_owner_and_histories_per_lane(self):
        four = credits(4, 8320)
        eight = credits(8, 8320)
        # Exact prompt_work sizeof minus fixed storage and the 16-row tail.
        self.assertEqual(four["expert"], 1641463824 - (16*2304*4 + 16 + 4608*4608*2) - 16*195172)
        self.assertEqual(eight["expert"], four["expert"])
        self.assertEqual(eight["shared"] - eight["expert"], 3 * (four["shared"] - four["expert"]))
        self.assertEqual(four["ring"] - four["shared"], 960 << 20)
        self.assertEqual(eight["ring"] - eight["shared"], 1920 << 20)
        for bad in ((2, 8320), (8, 8192)):
            with self.assertRaises(ValueError):
                credits(*bad)

    def test_duplicate_pick_consumes_window_without_second_credit(self):
        q = RepeatFrequency(match_slots=True)
        a = (0, 0)
        stage = dict(start=[a], payload=self.size, final=self.size, visits=[(0, [0, 0], [])])
        replay(stage, {a: 4}, ranking=q, unique=True)
        self.assertEqual(list(q.recent), [a, None])
        self.assertEqual(q.scores[a], 4)
        q.touch(a, {a: None}, False)
        self.assertEqual(q.scores[a], 12)
        for _ in range(128 * 192 - 1):
            q.advance(None, {a: None})
        self.assertEqual(q.scores[a], 4)
        self.assertEqual(q.counts[a], 1)
        with self.assertRaises(ValueError):
            replay(stage, {}, unique=True)

    def test_rank_training_uses_distinct_banks_and_complete_blocks(self):
        visits = [(i % 24, [0, 0], []) for i in range(BLOCK)]
        table = train(dict(visits=visits + [(0, [1], [])]), {}, 0)
        self.assertEqual(table[(0, 0, 0)], [24, 24 * 384])
        frozen = {key: list(v) for key, v in table.items()}
        q = ReuseRank({}, table)
        stage = dict(start=[], payload=0, final=24*self.size, visits=visits*2)
        self.assertEqual(replay(stage, {}, ranking=q)["upload"], 24*self.size)
        self.assertEqual(q.block, 1)
        self.assertEqual(q.count[(0, 0)], 16)
        self.assertEqual(table, frozen)

    def test_rank_recency_ablation_and_fallback(self):
        q = ReuseRank({}, {(0, 1, None): (8, 32), (0, 1, 1): (32, 32)})
        key = (0, 2)
        q.observe(key)
        q.block = 1
        self.assertEqual(q.score(key), 19)
        q.recency = False
        self.assertEqual(q.score(key), 8)
        self.assertEqual(q.score((0, 3)), 4)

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
        single, joint, partial = temporal_demand(trace, run, 2, [1, 2, 4])
        self.assertEqual((single["turns"], joint["turns"], partial["turns"]), (4, 2, 2))
        self.assertEqual(partial["devices"], joint["devices"])
        for g, arm in enumerate(joint["devices"]):
            control = single["devices"][g]
            self.assertEqual(control["separate"], control["grouped"])
            self.assertEqual(control["grouped"]["upload"], fair["devices"][g]["upload"])
            self.assertEqual(arm["separate"]["upload"], serial["devices"][g]["upload"])
            self.assertEqual(arm["grouped"]["operands"], 2*stages[g]["final"])
            self.assertEqual(arm["separate"]["operands"], 4*stages[g]["final"])
        with self.assertRaisesRegex(ValueError, "Invalid temporal depth"):
            temporal_demand(trace, run, 2, [0])
        with self.assertRaisesRegex(ValueError, "Incomplete paired steps"):
            rotation_demand(trace, run, 3, [1])

        # Grant enough joint space to keep both pairs, with one duplicate
        # and a GPU 1 bank initially stored only by GPU 0.
        for stage in stages:
            stage["final"] *= 2
        stages[0].update(start=[[0, 0], [24, 0]], payload=resident_bytes(0)+resident_bytes(24))
        stages[1].update(start=[[0, 0]], payload=resident_bytes(0))
        pool = pooled_demand(trace, run, 2)
        self.assertEqual(pool["duplicate"], resident_bytes(0))
        self.assertEqual(pool["remote"], resident_bytes(24))
        expected = sum(s["final"] for s in stages) - stages[0]["payload"]
        empty = sum(s["final"] for s in stages)
        self.assertEqual(pool["local_empty"], empty)
        for edge in ("begin", "end"):
            self.assertEqual(pool[edge], dict(fixed_floor=expected, frequency=expected, shared_empty=empty))
        with self.assertRaisesRegex(ValueError, "Incomplete paired steps"):
            pooled_demand(trace, run, 3)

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
        roomy = analyze(trace, run, prompts, 2, capacities=(192*self.size, 256*mx))
        self.assertEqual(roomy["stages"][0]["frequency_at_cap"]["upload"], 23*8*self.size)
        self.assertLess(roomy["stages"][1]["frequency_at_cap"]["upload"], tier["expert_upload_bytes"])
        self.assertEqual(analyze(trace, run, prompts, 2), stats)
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
