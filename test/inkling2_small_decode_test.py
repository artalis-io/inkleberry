"""Integrity checks for the independent Small decoder replay."""
from io import BytesIO
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_campaign import summarize
from analyze_small_union import timings
from analyze_small_forecast import deadlines, measure
from analyze_small_mtp_uploads import attribute
from analyze_small_pair_uploads import compare, fill_causes, route_lookback, solo_causes
from replay_small_decode import HEADER, VECTOR, RECORD, LAYERS, STEPS, PROVENANCE, record, traffic, verify
from replay_small_placement import placement
from replay_small_continuation import StripeCache, prompt_survival, prompt_union, replay, residency_floor, selection_coverage
from inkling2_small_blocks import resident_bytes
from inkling2_small_energy import board_delta, meter


class Decode(unittest.TestCase):
    def test_forecast_filters_residents_and_preserves_device_bytes(self):
        actual = list(range(8))
        predicted = [3, 10, 0, 1, 2, 4, 5, 6]
        rows = [[layer, 128, "0xf7", actual, actual[::-1], predicted, predicted, predicted]
                for layer in range(48)]
        size = 40 * resident_bytes(0) + 8 * resident_bytes(40)
        r = measure(rows, 128, 1, [0, size])
        self.assertEqual(r["missing"], size)
        self.assertEqual(r["set_changes"], 0)
        self.assertEqual(r["zero_1_useful"], size)
        self.assertEqual(r["prior_8_useful"], size - resident_bytes(0))
        self.assertEqual(r["last_4_extra"], size)
        self.assertEqual(r["agree_8_extra"], size)
        self.assertEqual(r["zero_overlap"], 7 * 48)
        for index, value in [(0, 1), (1, 129), (2, hex(1 << 384)), (3, actual[::-1]),
                             (4, [1] * 8), (5, [384] + predicted[1:]), (6, actual)]:
            bad = deepcopy(rows)
            bad[0][index] = value
            with self.assertRaises(ValueError):
                measure(bad, 128, 1, [0, size])
        with self.assertRaises(ValueError):
            measure(rows, 128, 1, [size, 0])
        with self.assertRaises(ValueError):
            measure(rows[:-1], 128, 1, [0, size])

    def test_forecast_whole_bank_deadline(self):
        actual = list(range(8))
        predicted = [8, 1, 0, 3, 2, 5, 6, 7]
        rows = [[layer, 128, "0xfc", actual, actual, predicted, predicted, predicted]
                for layer in range(2)]
        size = resident_bytes(0)
        visits = {(0, 0): (1, 1), (0, 1): (1, 1)}
        # One NVFP4 bank per card fits in 0.4 ms, none in 0.1 ms.
        r = deadlines(rows, [0, 700000], [400000, 800000], visits)
        self.assertEqual(r["matched_bytes"], 4 * size)
        self.assertEqual(r["zero_useful"], size)
        self.assertEqual(r["zero_extra"], size)
        self.assertEqual(r["oracle_useful"], 2 * size)
        short = int(0.0001 * 53.55 * 2**30)
        self.assertEqual(r["oracle_partial_useful"], 2 * short)
        self.assertEqual(r["zero_partial_extra"], short)
        self.assertEqual(r["zero_partial_useful"], int(0.0004 * 53.55 * 2**30) - size + short)
        self.assertEqual(r["early_oracle_useful"], 2 * size)
        self.assertEqual(r["prior_useful"], size)
        visits[0, 1] = (2, 0)
        r = deadlines(rows, [0, 700000], [400000, 800000], visits)
        self.assertEqual(r["excluded"], 1)
        self.assertEqual(r["excluded_bytes"], 2 * size)
        self.assertEqual(r["prior_useful"], 0)
        for starts in ([0], [0, 400000], [0, 900000]):
            with self.assertRaises(ValueError):
                deadlines(rows, starts, [400000, 800000], visits)

    def test_energy_requires_two_distinct_boards_and_advancing_counters(self):
        self.assertEqual(board_delta([2**40, 100], [2**40+123, 350]), [123, 250])
        for a, b in (([42], [50]), ([3, 5], [8, 4]), ([3, 5], [3, 6])):
            with self.assertRaises(ValueError):
                board_delta(a, b)
        for mask in ("", "0,1", "GPU-a,GPU-a", "GPU-a,GPU-b,GPU-c"):
            with self.assertRaises(ValueError), meter(mask):
                self.fail("Invalid GPU selection passed")

    def test_union_timings(self):
        rows = [[40, 11, 3]]
        lines = [f"40 {run} {arm} 14 2.5" for run in range(5) for arm in (0, 1)]
        self.assertEqual(timings(rows, lines)[0, 4, 1], 2.5)
        for invalid in ([], [lines[0]], ["40 4 1 13 2.5"], ["40 4 1 14 nan"], ["41 4 1 14 2.5"]):
            with self.assertRaises(ValueError):
                timings(rows, lines[:-1] + invalid)

    def test_prompt_union(self):
        stripes = [[[layer, e] for layer in range(48) for e in range(g, 8, 2)] for g in range(2)]
        size = sum(resident_bytes(layer) for layer in range(48))
        demand = [{str(e): 1 for e in range(8)} for _ in range(48)]
        event = dict(demand=demand, uploads=stripes, resident=[[], []])
        lane = dict(tc_picks=[192, 192], prefill_expert_tiers=[
            dict(gpu=g, expert_upload_bytes=4 * size) for g in range(2)])
        trace = dict(prompt_lanes=[event, deepcopy(event)],
                     demand=[{str(e): 2 for e in range(8)} for _ in range(48)])
        trace["prompt_lanes"][0]["resident"][0].append([0, 0])
        def stats():
            return prompt_union(trace, [lane, lane], [1, 1])
        self.assertEqual(stats(), dict(observed=16*size, shared=8*size, union=8*size,
                                        mandatory=8*size-resident_bytes(0), repeated_shared=8*size,
                                        reserve_per_gpu=192*resident_bytes(47), staged=8*size,
                                        staged_separate=16*size,
                                        peak_layer=[4*resident_bytes(47)]*2))
        # A full stripe of older entries can make room without losing the hit.
        event["resident"][0][:0] = [[47, e] for e in range(0, 384, 2)]
        self.assertEqual(stats()["staged"], 8*size-resident_bytes(0))
        self.assertEqual(stats()["staged_separate"], 16*size-2*resident_bytes(0))
        trace["prompt_lanes"][1]["uploads"][0][0][1] = 1
        with self.assertRaisesRegex(ValueError, "stripe"):
            stats()
        trace["prompt_lanes"][1]["uploads"][0][0][1] = 0
        lane["prefill_expert_tiers"][1]["expert_upload_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "totals"):
            stats()

    def test_demand_coverage_counts_repeated_picks_and_charges_shared_slots_once(self):
        trace = dict(pinned=[[0, 0]], prompt_lanes=[dict(demand=[{"0": 4, "1": 3}]),
                                                    dict(demand=[{"0": 5, "1": 4}])],
                     routes=[[0, list(range(8)) + list(range(1, 9))]] * 2)
        size = resident_bytes(0)
        both = selection_coverage(trace, 4, keep_pinned=True)
        self.assertEqual(both["lanes"], [dict(payload=size, covered=2, picks=16),
                                         dict(payload=2*size, covered=2, picks=16)])
        self.assertEqual(both["union_bytes"], [size, size])
        cold = selection_coverage(trace, 4, keep_pinned=False)
        self.assertEqual(cold["union_bytes"], [0, size])
        self.assertEqual(cold["lanes"][0]["covered"], 0)
        with self.assertRaises(ValueError):
            selection_coverage(trace, 0, keep_pinned=True)

    def test_prompt_survival_counts_unique_decode_keys(self):
        # The second prefill trades expert 0 for 8. Both lanes reuse 1..7.
        after = [[[0, 8]], [[0, 1]]]
        before = [[[0, 0]], [[0, 1]]]
        for gpu in range(2):
            for rows in (before, after):
                rows[gpu].extend([47, e] for e in range(10 + gpu, 20, 2))
        routes = [[l, list(range(8)) + list(range(1, 9)),
                   (7 if l == 0 else 9) * resident_bytes(l), 100, 0] for l in range(48)]
        trace = dict(initial=after, routes=routes * 2, width=2, striped=True, pinned=[],
                     demand=[{"1": 1}] * 48, prompt_lanes=[{}, dict(resident=before)])
        total = sum(row[2] for row in routes)
        size = resident_bytes(0)
        stats = prompt_survival(trace, 2, [total, total])
        self.assertEqual(stats, dict(resident=2*size+10*resident_bytes(47), unique=total+2*size, dropped=size,
                                     first_lost=size, second_gained=size,
                                     compulsory=total, above_floor=total))
        before[0].append([0, 0])
        with self.assertRaisesRegex(ValueError, "resident stripe"):
            prompt_survival(trace, 2, [total, total])

    def test_pair_upload_attribution(self):
        # Both histories pick 0..7 twice. Each isolated layer owner
        # must fetch the four peers even though the stripes cover all.
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        ids = list(range(8))
        solo = dict(initial=initial, routes=[[l, ids, 4*resident_bytes(l) if i == 0 else 0, 1, 0]
                                           for i in range(2) for l in range(48)])
        pair = dict(initial=initial, width=2, striped=True, pinned=[], demand=[{"1": 1}]*48,
                    routes=[[l, ids*2, 0, 1, 0] for l in range(48)]*2)
        totals = [4*sum(resident_bytes(l) for l in range(start, start+24)) for start in (0, 24)]
        size = resident_bytes(47)
        pair["routes"][-1] = [47, ids*2, size, 1, 0]
        counts = [[size, 0], totals, totals]
        row = compare(pair, solo, solo, 2, counts)[47]
        self.assertEqual(row["serial"]["remote"], 8*size)
        self.assertEqual(row["serial"]["first"], 8*size)
        self.assertEqual(row["pair"]["extra"], size)
        self.assertEqual(row["pair"]["first"], 0)
        pair["routes"][-1][1] = ids + list(range(1, 9))
        with self.assertRaisesRegex(ValueError, "history differs"):
            compare(pair, solo, solo, 2, counts)
        pair["routes"][-1][1] = ids + list(range(2, 10))
        with self.assertRaisesRegex(ValueError, "ownership"):
            compare(pair, solo, solo, 2, counts)

    def test_ranked_stripe_start_preserves_byte_budget_and_ignores_future_picks(self):
        from analyze_small_pair_uploads import ranked_start
        size = resident_bytes(0)
        trace = dict(initial=[[[0, 0], [1, 0]], []], demand=[{"0": 1, "2": 5, "1": 10}, {"0": 4}],
                     routes=[[0, [2], 0, 1, 0]])
        result = ranked_start(trace, 0)
        self.assertEqual(result["observed"]["first"], size)
        self.assertEqual(result["ranked"]["upload"], 0)
        self.assertEqual(result["ranked"]["payload"], 2 * size)
        trace["routes"][0][1] = [0]
        self.assertEqual(ranked_start(trace, 0)["ranked"]["first"], size)

    def test_lookback_uses_prior_input_only_and_unions_predictions(self):
        size = resident_bytes(40)
        trace = dict(routes=[], decode_fills=[])
        for ids in ([0, 2], [2, 4], [0, 2, 4, 6]):
            for layer in range(48):
                picks = ids if layer == 40 else []
                trace["routes"].append([layer, picks, len(picks) * size])
                trace["decode_fills"].append([[[layer, e] for e in picks], []])
        self.assertEqual(route_lookback(trace, [9, 7, 9, 7]),
                         dict(upload=8*size, previous=3*size, same_token=2*size, either=4*size))
        with self.assertRaises(ValueError):
            route_lookback(trace, [9, 7, 9])
        trace["routes"][0][0] = 1
        with self.assertRaises(ValueError):
            route_lookback(trace, [9, 7, 9, 7])

    def test_single_stripe_causes_require_matching_untraced_outputs(self):
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        initial[0].remove([0, 0])
        size = resident_bytes(0)
        trace = dict(initial=initial, width=1, striped=True, pinned=[],
                     demand=[{str(e): 1 for e in range(8)}]*48,
                     routes=[[l, list(range(8)), size if not l else 0, 50, 0] for l in range(48)],
                     decode_fills=[[[[0, 0]], []]] + [[[], []] for _ in range(47)])
        tiers = [dict(gpu=0, misses=1, hits=191, expert_upload_bytes=size, mxfp8_upload_bytes=0),
                 dict(gpu=1, misses=0, hits=192, expert_upload_bytes=0, mxfp8_upload_bytes=0)]
        run = dict(tokens=[10, 11], logits_sha256="a"*64, prefill_logits_sha256="b"*64,
                   tc_picks=[192, 192], solo_remote=192, decode_expert_tiers=tiers)
        config = dict(continuation="scalar-stripe-v1", prompts=[[1]], prompt_turnover=False, layer_cut=24)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            serial, trial = Path(a), Path(b)
            (serial / "generation.json").write_text(json.dumps(dict(config, runs=[run])))
            (trial / "continuation-0.json").write_text(json.dumps(trace))

            def analyze(**changes):
                traced = dict(run, continuation_trace=True)
                traced.update(changes)
                (trial / "generation.json").write_text(json.dumps(dict(config, runs=[traced])))
                return list(solo_causes(serial, trial))

            self.assertEqual(analyze()[0]["windows"], [dict(compulsory=size)])
            with self.assertRaisesRegex(ValueError, "Missing untraced"):
                list(solo_causes(serial, trial, tail=True))
            (serial / "generation.json").write_text(json.dumps(dict(config, runs=[dict(run, decode_seconds=[0.1])])))
            self.assertEqual(next(solo_causes(serial, trial, tail=True))["tail_bytes"],
                             {"early_tail": dict(steps=1, compulsory=size)})
            for delta in (dict(logits_sha256="c"*64), dict(continuation_trace=False),
                          dict(decode_expert_tiers=[tiers[0], dict(tiers[1], mxfp8_upload_bytes=size)]),
                          dict(decode_expert_tiers=[tiers[0], dict(tiers[1], hits=191)])):
                with self.assertRaises(ValueError):
                    analyze(**delta)
            with self.assertRaises(ValueError):
                fill_causes(trace, 1, tiers)

    def test_temporal_fills_separate_shared_rejected_reused_and_tail(self):
        size = resident_bytes(0)
        ids = list(range(8))
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        routes = [[l, ids*2, 0, 100, 0] for _ in range(2) for l in range(48)]
        fills = [[[], []] for _ in routes]
        routes[0][1:3] = [ids + list(range(1, 9)), 3*size]
        fills[0] = [[[0, 0], [0, 8]], [[0, 1]]]
        routes[48][1:3] = [list(range(1, 9)) + list(range(2, 10)), size]
        fills[48] = [[], [[0, 9]]]
        trace = dict(initial=initial, routes=routes, width=2, striped=True, pinned=[],
                     demand=[{"1": 1}]*48, decode_fills=fills)
        blocks = [dict(rows=2, proposals=[1], accepted=0, discarded=1, upload_bytes=[2*size, size]),
                  dict(rows=2, proposals=[2], accepted=1, discarded=0, upload_bytes=[0, size]),
                  dict(rows=1, proposals=[], accepted=0, discarded=0, upload_bytes=[0, size])]
        run = dict(blocks=blocks, decode_upload_bytes=[2*size, 3*size], tokens=list(range(5)))
        packed = attribute(trace, run, packing=True)
        costs = packed.pop("packing")
        self.assertEqual(packed, attribute(trace, run))
        self.assertEqual([costs[k]["passes"] for k in ("actual", "gated", "depth1", "depth2", "depth4")],
                         [2, 2, 3, 2, 1])
        self.assertEqual(costs["actual"]["operands"] - costs["gated"]["operands"], size)
        bank = sum(resident_bytes(l) for l in range(48))
        self.assertEqual(costs["depth1"]["operands"], 24*bank)
        self.assertEqual(costs["depth4"]["operands"], 8*bank + 2*size)
        result = attribute(trace, run)
        for k in ("shared", "anchor_only", "rejected_only", "rejected_reused", "accepted_only",
                  "rejected_critical", "tail"):
            self.assertEqual(result[k], size, k)
        self.assertEqual(result["critical"], 3*size)
        extra = dict(trace, initial=[initial[0]+[[0, 1]], initial[1]])
        with self.assertRaisesRegex(ValueError, "off-stripe"):
            attribute(extra, run)
        self.assertEqual(attribute(extra, run, (size, 0)), dict(result, off_stripe=size))
        self.assertEqual(result["steps"], 4)
        with self.assertRaises(ValueError):
            attribute(dict(trace, routes=routes[:-1]), run)
        with self.assertRaises(ValueError):
            attribute(trace, dict(run, decode_upload_bytes=[3*size, 2*size]))
        with self.assertRaises(ValueError):
            attribute(trace, dict(run, blocks=blocks[::-1]))
        blocks[0]["upload_bytes"] = [size, 2*size]
        with self.assertRaisesRegex(ValueError, "Block upload"):
            attribute(trace, run)

    def test_striped_fill_causes_follow_real_uploads(self):
        size = resident_bytes(0)
        ids = list(range(8))
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        initial[0].remove([0, 0])
        routes = [[l, ids*2, 0, 100, 0] for _ in range(2) for l in range(48)]
        fills = [[[], []] for _ in routes]
        routes[0][2], routes[48][2] = 2*size, size
        fills[0] = [[[0, 0]], [[0, 1]]]
        fills[48] = [[[0, 0]], []]
        trace = dict(initial=initial, routes=routes, width=2, striped=True, pinned=[],
                     demand=[{"1": 1}]*48, decode_fills=fills)
        tiers = [dict(gpu=i, misses=n, expert_upload_bytes=n*size) for i, n in enumerate((2, 1))]
        result = fill_causes(trace, 2, tiers)
        self.assertEqual(result["windows"], [dict(compulsory=size, lost_prompt=size, reload=size)])
        tail = fill_causes(trace, 2, tiers, timing=[0.1, 0.3])["tail_bytes"]
        self.assertEqual(tail["early_tail"], dict(steps=1, recent=size))
        self.assertEqual(tail["early_rest"], dict(steps=1, compulsory=size, lost_prompt=size))
        for bad in ([0.1], [0, 0.1], [float("nan"), 0.1]):
            with self.assertRaises(ValueError):
                fill_causes(trace, 2, tiers, timing=bad)
        self.assertEqual(result["layers"][0]["reload_1_8"], size)
        self.assertEqual(result["layers"][0]["larger_stripe_bytes"], 2*size)
        self.assertEqual(result["layers"][0]["single_callbacks"], 1)
        self.assertEqual(result["layers"][0]["dual_callbacks"], 1)
        self.assertEqual(result["layers"][1]["resident_callbacks"], 2)
        times = [[0, 10, [], []] for _ in routes]
        times[0], times[48] = [1, 96, [[5, 85]], [[10, 30]]], [0, 60, [[5, 60]], []]
        report = fill_causes(dict(trace, fill_ns=times), 2, tiers, timing=[0.1, 0.3])
        self.assertEqual(report["tail_bytes"], tail)
        timed = report["layers"]
        self.assertEqual(timed[0]["dual_refill_ns"], 95)
        self.assertEqual(timed[0]["dual_upload_ns"], 80)
        self.assertEqual(timed[0]["dual_overlap_ns"], 20)
        self.assertEqual(timed[0]["single_upload_ns"], 55)
        self.assertEqual(timed[1]["resident_refill_ns"], 20)
        with self.assertRaisesRegex(ValueError, "timing"):
            fill_causes(dict(trace, fill_ns=times[:-1]), 2, tiers)
        for calls in ([], [[0, 4]], [[1, 97]], [[5, 3]], [[True, 5]]):
            bad = [[1, 96, calls, [[10, 30]]], *times[1:]]
            with self.assertRaisesRegex(ValueError, "timing"):
                fill_causes(dict(trace, fill_ns=bad), 2, tiers)
        for replacement in ([[[0, 2]], [[0, 1]]], [[[0, 0], [0, 0]], []],
                            [[[0, 1]], [[0, 0]]], [[[0, 0]], [[0, 9]]], [[[0, 0]]]):
            with self.assertRaises(ValueError):
                fill_causes(dict(trace, decode_fills=[replacement, *fills[1:]]), 2, tiers)
        with self.assertRaises(ValueError):
            fill_causes(dict(trace, decode_fills=fills[:-1]), 2, tiers)
        with self.assertRaisesRegex(ValueError, "counters"):
            fill_causes(trace, 2, [dict(tiers[0], misses=1), tiers[1]])

    def test_seeded_residency_floor(self):
        # Both rows reuse the same eight picks per layer. Prompt stripes
        # can retain everything, layer owners must load the other half.
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        routes = [[l, list(range(8)) * 2, 0, 100, 0] for l in range(48)]
        trace = dict(initial=initial, routes=routes * 2, width=2)
        capacity = sum(4 * resident_bytes(l) for l in range(48))
        roomy = [2 * capacity] * 2
        fixed = residency_floor(trace, 2, [0, 0])
        grown = residency_floor(trace, 2, [0, 0], roomy)
        for g in range(2):
            first = sum(4 * resident_bytes(l) for l in range(24*g, 24*(g+1)))
            self.assertEqual(fixed["stripe"][g]["minimum"], 0)
            self.assertEqual(fixed["initial_owner"][g]["minimum"], 0)
            self.assertEqual(fixed["local"][g]["compulsory"], first)
            self.assertEqual(grown["local"][g], dict(initial=capacity, capacity=roomy[g],
                                                     compulsory=first, minimum=first, reload=0, lru=first))
        self.assertGreater(fixed["local"][1]["reload"], 0)
        for devices in fixed.values():
            for record in devices:
                self.assertGreaterEqual(record["lru"], record["minimum"])
        with self.assertRaisesRegex(ValueError, "reconcile"):
            residency_floor(trace, 2, [0, 1])

    def test_striped_frequency_floor_holds_active_slots_and_uses_prompt_counts(self):
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        size = resident_bytes(0)
        routes = [[l, list(range(8)), 0, 100, 0] for l in range(48)]
        # First visit replaces expert 6. Prompt demand favors layer 1
        # over 6 even though layer 1 is older in the initial stripe.
        initial[0].append(initial[0].pop(3))
        routes[0] = [0, [0, 1, 2, 3, 4, 5, 7, 8], size, 100, 0]
        demand = [{str(e): 256 for e in range(8)} for _ in range(48)]
        demand[0]["6"] = 1
        trace = dict(initial=initial, routes=routes, striped=True, width=1, demand=demand, pinned=[])
        a, b = residency_floor(trace, 1, [size, 0])["stripe"]
        self.assertEqual(a["minimum"], size)
        self.assertEqual(a["frequency_bytes"], size)
        self.assertGreater(a["lru"], size)
        self.assertEqual(b["frequency_bytes"], 0)
        demand[0]["6"] = 256
        self.assertGreater(residency_floor(trace, 1, [size, 0])["stripe"][0]["frequency_bytes"], size)
        grown = [d["initial"] + size for d in (a, b)]
        self.assertEqual(residency_floor(trace, 1, [size, 0], grown)["stripe"][0]["frequency_bytes"], size)

    def test_initial_owner_assigns_new_picks_to_layer_owner(self):
        initial = [[[l, e] for l in range(48) for e in range(8)] for _ in range(2)]
        routes = [[l, list(range(8)), 0, 100, 0] for l in range(48)]
        size = resident_bytes(0)
        # New odd pick for GPU 0. Existing even pick is only on GPU 1.
        initial[0].remove([0, 0])
        routes[0][1][-1] = 9
        routes[0][2] = 2 * size
        result = residency_floor(dict(initial=initial, routes=routes), 1, [2 * size, 0])
        self.assertEqual([r["compulsory"] for r in result["local"]], [2 * size, 0])
        self.assertEqual([r["compulsory"] for r in result["stripe"]], [size, size])
        self.assertEqual([r["compulsory"] for r in result["initial_owner"]], [size, 0])

    def test_continuation(self):
        initial = [[[layer, e] for layer in range(48) for e in range(g, 8, 2)] for g in range(2)]
        routes = [[layer, list(range(8)), 0, 100, 0] for layer in range(48)]
        trace = dict(initial=initial, routes=routes)
        self.assertEqual(replay(trace, 1, [0, 0])["uploads"], [0, 0])
        size = resident_bytes(47)
        remote = replay(trace, 1, [0, 0], mode="peer-hits")
        self.assertEqual((remote["remote_layers"], remote["remote_rows"]), (48, 192))
        routes[-1][1][-2:] = [8, 9]
        routes[-1][2] = 2 * size
        result = replay(trace, 1, [0, 2 * size])
        self.assertEqual(result["uploads"], [size, size])
        local = replay(trace, 1, [0, 2 * size], mode="peer-hits")
        self.assertEqual(local["uploads"], [0, 2 * size])
        self.assertEqual(result["layer_max_sum"], size)
        self.assertEqual(result["compulsory"], 2 * size)
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 0])
        with self.assertRaises(ValueError):
            replay(trace, 2, [0, 2 * size])
        routes[-1][1][-1] = 8
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 2 * size])

    def test_joint_continuation_counts_shared_refills_once(self):
        initial = [[[layer, e] for layer in range(48) for e in range(g, 8, 2)] for g in range(2)]
        size = resident_bytes(47)
        routes = [[layer, list(range(8)) * 2, 0, 100, 0] for layer in range(48)]
        routes[-1][1] = list(range(2, 10)) * 2
        routes[-1][2] = 2 * size
        trace = dict(initial=initial, routes=routes, width=2)
        result = replay(trace, 1, [0, 2 * size])
        self.assertEqual(result["uploads"], [size, size])
        self.assertEqual(result["layer_max_sum"], size)
        self.assertEqual(result["remote_rows"], 48 * 8)
        self.assertEqual(result["selected_bytes"], result["union_bytes"] * 2)
        self.assertEqual((result["uploading_layers"], result["dual_upload_layers"]), (1, 1))
        expanded = [n + size for n in result["initial_bytes"]]
        growing = replay(trace, 1, [0, 2 * size], budgets=expanded)
        self.assertEqual(growing["budgets"], expanded)
        self.assertEqual(growing["initial_bytes"], result["initial_bytes"])
        self.assertEqual(growing["uploads"], result["uploads"])
        for budgets in ([1, 1], [size], [0, 1]):
            with self.assertRaises(ValueError):
                replay(trace, 1, [0, 2 * size], budgets=budgets)
        with self.assertRaises(ValueError):
            replay(dict(trace, width=1), 1, [0, 2 * size])
        routes[-1][1][-1] = 8
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 2 * size])

    def test_protected_replay_keeps_hits_under_repeated_scan(self):
        cache = StripeCache()
        size = resident_bytes(0)
        cache.budget = size * 3
        cache.limit = size * 2
        for e in (0, 2, 4, 0, 6, 8, 0):
            cache.select((0, e), set())
        self.assertEqual(list(cache.hot), [(0, 0)])
        self.assertEqual(cache.miss_bytes, 5 * size)
        self.assertEqual(cache.bytes, cache.budget)
        cache.select((0, 10), {(0, 6), (0, 8)})
        self.assertFalse(cache.hot or cache.hot_bytes)
        with self.assertRaises(ValueError):
            cache.select((0, 0), set(cache.entries))

    def test_striped_demand_only_changes_initial_eviction_order(self):
        initial = [[[l, e] for l in range(48) for e in range(g, 8, 2)] for g in range(2)]
        size = resident_bytes(0)
        routes = [[l, list(range(8)) * 2, 0, 100, 0] for l in range(48)]
        # First use adds 8 in place of 6, then requests 0 in the other lane.
        routes[0] = [0, [1, 2, 3, 4, 5, 7, 8, 10] + [0, 1, 2, 3, 4, 5, 7, 8], 2*size, 100, 0]
        trace = dict(initial=initial, routes=routes, striped=True, width=2,
                     demand=[{str(e): 10 for e in range(8)} for _ in range(48)], pinned=[[0, 8]])
        trace["demand"][0]["6"] = 1
        trace["demand"][1]["6"] = 1
        routes[1][1] = [0, 1, 2, 3, 4, 5, 7, 8] * 2
        routes[1][2] = size
        actual = [3*size, 0]
        result = replay(trace, 1, actual, mode="demand")
        self.assertEqual(result["pinned_misses"], size)
        self.assertLess(sum(result["uploads"]), sum(replay(trace, 1, actual)["uploads"]))
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 0])
        with self.assertRaises(ValueError):
            replay(trace, 1, actual, mode="local")
        trace["demand"][1]["6"] = -1
        with self.assertRaises(ValueError):
            replay(trace, 1, actual, mode="demand")

    def test_local_cut_preserves_recorded_ownership(self):
        # The recorded miss belongs to GPU 1 even if the replay moves layer 24.
        initial = [[[layer, e] for layer in range(48) for e in range(8)] for _ in range(2)]
        routes = [[layer, list(range(8)), 0, 100, 0] for layer in range(48)]
        size = resident_bytes(24)
        routes[24][1][-1] = 8
        routes[24][2] = size
        trace = dict(initial=initial, routes=routes)
        self.assertEqual(replay(trace, 1, [0, size], mode="local")["uploads"], [0, size])
        self.assertEqual(replay(trace, 1, [0, size], mode="local", cut=25)["uploads"], [size, 0])
        with self.assertRaises(ValueError):
            replay(trace, 1, [size, 0], mode="local", cut=25)
        for mode, cut in (("local", 0), ("local", 48), ("stripe", 25), ("peer-hits", 25)):
            with self.assertRaises(ValueError):
                replay(trace, 1, [0, size], mode=mode, cut=cut)

    def test_record(self):
        def row(ids, weight=1.0):
            return HEADER.pack(0, *ids, *([weight]*8)) + bytes(VECTOR) + b"x"*VECTOR
        valid = row(range(8))
        ids, route, x, y = record(BytesIO(valid), 0, 0)
        self.assertEqual((ids, route, x, y), (list(range(8)), valid[4:68], bytes(VECTOR), b"x"*VECTOR))
        for bad in (valid[:-1], row(range(377, 385)), row([0]*8), row(range(8), float("nan"))):
            with self.assertRaises(ValueError):
                record(BytesIO(bad), 0, 0)
        with self.assertRaises(ValueError):
            record(BytesIO(valid*2), 0, 1)

    def test_union(self):
        plans = placement([])
        size = resident_bytes(0)
        steps = [[[list(range(8)), list(range(4, 12))]]]
        cap = [12*size]*2
        replay = traffic([], steps, plans["stripe"], cap)
        self.assertEqual(replay["distinct"], 12)
        self.assertEqual(replay["picks"], 16)
        self.assertEqual(replay["cold_uploads"], [12*size])
        self.assertEqual(replay["uploads"], [0])
        self.assertEqual(replay["peer"], 10*VECTOR)
        with self.assertRaises(ValueError):
            traffic([], steps, plans["layer"], [11*size]*2)

    def test_source_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture, baseline = Path(tmp)/"source", Path(tmp)/"reference"
            capture.mkdir()
            baseline.mkdir()
            report = dict(PROVENANCE, profile="cpu-avx2-fp32-v1", layer_cut=24, generate=128,
                          prompts=[[i]*128 for i in range(4)],
                          runs=[dict(tokens=[i]*128, logits_sha256="b"*64, decode_capture=True)
                                for i in range(4)])
            for i in range(4):
                with (capture/f"decode-{i}.bin").open("xb") as f:
                    f.truncate(RECORD*LAYERS*STEPS)
            for d in (capture, baseline):
                (d/"generation.json").write_text(json.dumps(report))
            self.assertEqual(verify(capture, baseline), report["prompts"])
            for field, invalid in (("revision", "other"), ("profile", "other")):
                (baseline/"generation.json").write_text(json.dumps({**report, field: invalid}))
                with self.assertRaises(ValueError):
                    verify(capture, baseline)
            report["runs"][3]["logits_sha256"] = "0"*64
            (baseline/"generation.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verify(capture, baseline)

    def test_capture_is_not_a_timing_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)/"generation.json"
            for flag in ("decode_capture", "continuation_trace"):
                report.write_text(json.dumps(dict(prompts=[[1]], runs=[{flag: True}])))
                with self.assertRaisesRegex(ValueError, "diagnostic"):
                    summarize(report)


if __name__ == "__main__":
    unittest.main()
