"""Accounting tests for independent Small prompt and decode phases."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_campaign import solo_phase, completion_curve, stable_lead, compare_solo_crossover, compare_solo_window, compare_solo_stripe, compare_decode_stage, compare_prefetch_turnover, prompt_slots, prompt_uploads, corpus_inputs, compare_decode_clip, compare_mixed, compare_peer, compare_mtp, compare_prefill, compare_schedule, compare_turnover, summarize
from analyze_small_link import summarize as summarize_links
from analyze_small_suffix_trace import classify, partition, split_steps
from analyze_small_gate import gate_schedule
from analyze_small_submit import decode_boundaries, decode_events, decode_gaps, owner_calls, refill_start, refill_suffix, submission_gaps
from analyze_small_long import attention, check_stripe_legs, kernel_partition, label_uploads, logical_traffic, native_projection, projections, tc_projections
from analyze_small_campaign import stripe_link_bounds, expert_layouts, resident_balance, stripe_cost_ranges, warm_step_tail, resident_graph_shapes, stripe_start_skew, callback_gaps, check_continuation_panel, resident_stripe_phases, stripe_post_windows, pair_attention_windows, pair_projection_timing, checked_stage_events, expert_events, refill_bounds, scalar_post_spans, scalar_stripe_handoff, scalar_dense_traffic, scalar_split_timing, scalar_refills, continuation, joint_continuation, split_delay, stage_continuation, pair_refill_timing, direction, expert_overlap, expert_uploads, idle_attribution, stage_activity, stage_transfers, utilization, striped_handoff, striped_summary


class Continuation(unittest.TestCase):
    def test_solo_first_interval_is_visible_and_included_in_throughput(self):
        tiers = [dict(pinned_upload_bytes=0, expert_upload_bytes=0)]
        ram = dict(process_storage_read_bytes=0)
        rows = [dict(prefill_seconds=1, decode_seconds=[pause] + [0.03125] * 510,
                     prefill_expert_tiers=tiers, decode_expert_tiers=tiers, prefill_ram=ram, decode_ram=ram)
                for pause in (0.25, 0.125)]
        result = solo_phase(rows)
        self.assertEqual(result["first_itl_median_ms"], 187.5)
        self.assertEqual(result["first_itl_max_ms"], 250)
        self.assertEqual(result["p99_ms"], 31.25)
        self.assertEqual(result["decode_tps"], 1022 / (0.375 + 1020 * 0.03125))
        with self.assertRaisesRegex(ValueError, "Missing decode intervals"):
            solo_phase([rows[0], dict(rows[1], decode_seconds=[])])

    def test_solo_windows_split_each_request_before_pooling(self):
        def row(times):
            tiers = [dict(pinned_upload_bytes=0, expert_upload_bytes=0)]
            ram = dict(process_storage_read_bytes=0)
            return dict(prefill_seconds=4, decode_seconds=times, prefill_expert_tiers=tiers,
                        decode_expert_tiers=tiers, prefill_ram=ram, decode_ram=ram)

        first = row([0.25] * 128 + [1])
        second = row([0.5] * 128 + [2, 3])
        summary = solo_phase([first, second])
        windows = summary["decode_windows"]
        self.assertEqual(windows["first_128"], dict(useful=256, decode_s=96, decode_tps=256/96, p99_ms=500))
        self.assertEqual(windows["remaining"], dict(useful=3, decode_s=6, decode_tps=.5, p99_ms=3000))
        for key in ("useful", "decode_s"):
            self.assertEqual(sum(w[key] for w in windows.values()), summary[key])
        self.assertNotIn("decode_windows", solo_phase([first, row([1] * 128)]))
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "Invalid decode intervals"):
                solo_phase([row([1] * 128 + [bad])])

    def test_stripe_link_bounds(self):
        steps = [(0, 500), (500, 990)]
        posts = [(i, i + 9) for base in (0, 500) for i in range(base, base + 480, 10)]
        nv, mx = map(sum, expert_layouts())
        copies = [(1, 2, 0, nv // 2), (2, 4, 0, nv + nv // 2), (401, 405, 1, mx),
                  (502, 504, 1, nv), (503, 505, 0, nv)]
        size = 4 * nv + mx
        schedule = []
        rows = stripe_link_bounds(steps, posts, copies, size, schedule=schedule)
        self.assertEqual(schedule, [(0, 0, 2, 0), (0, 40, 0, 1), (1, 0, 1, 1)])
        self.assertEqual(rows["slowest_5pct"], dict(steps=1, refills=2, single_misses=1,
                         fixed=2 * nv + mx, balanced_whole=nv + mx, payload=2 * nv + mx))
        self.assertEqual(rows["rest"]["fixed"], nv)
        self.assertEqual(rows["rest"]["balanced_whole"], nv)
        with self.assertRaises(ValueError):
            stripe_link_bounds(steps, posts, copies[:-1], size)
        for bad in [copies[::-1], [(1, 2, 1, nv // 2)] + copies[1:],
                    [(1, 2, 0, 9 * nv)], [(9, 11, 0, nv)], [(500, 502, 2, nv)]]:
            with self.assertRaises(ValueError):
                stripe_link_bounds(steps, posts, bad, sum(row[-1] for row in bad))

    def test_link_replay(self):
        labels = ["rest"] * 129 + ["slowest_5pct"]
        visits = [(128, 40, 1, 0), (129, 1, 1, 1)]
        rows = [f"{r} {m} {a} {b} {c} {d} {gpu} {a * 100 + gpu} {a * 100 + 5 + gpu}"
                for r in range(4) for m in (range(3) if r % 2 == 0 else reversed(range(3)))
                for a, b, c, d in visits for gpu in (1, 0)]
        result = list(summarize_links(visits, labels, iter(rows)))
        self.assertEqual(len(result), 12)
        self.assertEqual(result[0]["rest"], 5e-6)
        self.assertEqual(result[0]["slowest_5pct"], 6e-6)
        for bad in (rows[:-1], rows + rows, [rows[1]] + rows[1:], rows[::-1]):
            with self.assertRaises(ValueError):
                list(summarize_links(visits, labels, iter(bad)))

        split = [r.replace("128 40 1 0 ", "128 40 1 1 ").replace("129 1 1 1 ", "129 1 2 2 ") for r in rows]
        halves = list(summarize_links(visits, labels, iter(split), halves=True))
        self.assertEqual(halves[0]["rest"], 6e-6)
        self.assertEqual(halves[0]["dual"], result[0]["dual"])
        self.assertAlmostEqual(halves[0]["single"], result[0]["single"] * 5 / 6)
        for data, flag in ((rows, True), (split, False)):
            with self.assertRaises(ValueError):
                list(summarize_links(visits, labels, iter(data), halves=flag))

    def test_stripe_service(self):
        posts = [(i, i + 19) for i in range(0, 960, 20)]
        nv = sum(expert_layouts()[0])
        copies = [(1, 8, 0, nv), (3, 5, 1, nv), (7, 11, 1, nv), (22, 24, 0, nv)]
        service = {}
        stripe_link_bounds([(0, 960)], posts, copies, 4 * nv, service=service)
        row = service["slowest_5pct"]
        self.assertEqual(row["dual"], dict(visits=1, bytes=3 * nv, last_device_bytes=2 * nv,
                         both_busy_ns=3, busy_ns=6, start_delay_ns=2, gaps_ns=2, envelope_ns=10))
        self.assertEqual(row["single"], dict(visits=1, bytes=nv, last_device_bytes=nv,
                         both_busy_ns=0, busy_ns=2, start_delay_ns=0, gaps_ns=0, envelope_ns=2))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            stripe_link_bounds([(0, 960)], posts, [(1, 8, 0, nv), (7, 9, 0, nv)], 2 * nv)

    def test_suffix_step_partition(self):
        steps = [(0, 100), (110, 150), (155, 180)]
        events = [(5, 65, 0, 1, 80), (15, 55, 1, None, 0), (111, 121, 1, 1, 16)]
        activity = [(a, b) for a, b, *_ in events] + [(160, 170)]
        decisions = [(0, 2), (6, 1), (-1, 1)]
        spans = classify(steps, [(156, 175)], decisions)
        result = partition(spans, activity, events)
        self.assertAlmostEqual(result["hit"]["kernel_s"] * 1e9, 40)
        self.assertAlmostEqual(result["hit"]["exposed_s"] * 1e9, 20)
        self.assertEqual(result["reject"]["expert_bytes"], 16)
        self.assertAlmostEqual(result["scalar"]["other_copy_s"] * 1e9, 10)
        self.assertAlmostEqual(result["scalar"]["idle_s"] * 1e9, 15)
        with self.assertRaisesRegex(ValueError, "between"):
            partition(spans, sorted(activity + [(101, 105)]), events)
        for fallback in ([], [(1, 9)], [(156, 170), (171, 175)]):
            with self.assertRaisesRegex(ValueError, "fallback"):
                classify(steps, fallback, decisions)
        with self.assertRaises(ValueError):
            classify(steps[:-1], [], decisions)

    def test_suffix_phases(self):
        step = [(0, 100, "hit")]
        posts = [(2*i+1, 2*i+2) for i in range(48)]
        phases = split_steps(step, posts)
        self.assertEqual(len(phases), 97)
        self.assertEqual(phases[-2:], [(95, 96, "hit_experts"), (96, 100, "hit_end")])
        for bad in (posts[1:], posts + [(97, 98)], posts[:-1] + [(99, 101)]):
            with self.assertRaisesRegex(ValueError, "callback"):
                split_steps(step, bad)

    def test_warm_step_tail(self):
        steps = [(0, 100), (110, 150)]
        events = [(5, 65, 0, 1, 80), (15, 55, 1, None, 0), (111, 121, 1, 0, 16)]
        activity = [(a, b) for a, b, *_ in events]
        result = warm_step_tail(steps, events, activity, 96)
        self.assertEqual(result["slowest_5pct"], dict(calls=1, wall_s=1e-7, idle_s=4e-8,
                                                   expert_bytes=80, exposed_expert_s=2e-8))
        self.assertEqual(result["rest"]["expert_bytes"], 16)
        with self.assertRaisesRegex(ValueError, "Unreconciled"):
            warm_step_tail(steps, events, activity, 95)
        with self.assertRaisesRegex(ValueError, "outside"):
            warm_step_tail(steps, events, sorted(activity + [(101, 105)]), 96)

    def test_synchronous_callback_gaps(self):
        spans = [(2, 20, "attention"), (23, 28, "resident"), (28, 36, "attention")]
        events = [(0, 2), (3, 10), (4, 6), (9, 13), (15, 17), (20, 22), (23, 28), (32, 34)]
        gaps = callback_gaps(spans, events)
        self.assertEqual(gaps["attention"], dict(entry=5e-9, inside=2e-9, exit=5e-9))
        self.assertEqual(sum(gaps["resident"].values()), 0)
        for bad in ([], [(1, 3)], [(4, 21)], [(4, 4)], [(4, 7), (3, 6)]):
            with self.assertRaises(ValueError):
                callback_gaps(spans[:1], bad)
        with self.assertRaises(ValueError):
            callback_gaps(spans[:1] * 2, events)

    def chunks(self, *intervals):
        sizes = (10616832, 1327104, 5308416, 663552)
        return [(a, b, size) for (a, b), size in zip(intervals, sizes, strict=True)]

    def test_full_miss_and_resident_decode_callbacks(self):
        spans = [(0, 40), (40, 50)]
        kernels = [(t, t + 1) for t in range(4, 36, 2)] + [(41, 43), (45, 48)]
        self.assertEqual(split_delay(spans, kernels, self.chunks((0, 1), (1, 2), (2, 3), (3, 4))),
                         dict(misses=1, mixed=0, fallback=1, early=0, median_gap_us=None,
                              projection_overlap=dict(multi=0, resident_ns=0, cold_ns=0,
                                                      resident_extra_ns=0, combined_extra_ns=0),
                              refill_s=dict(before=0, within=0, between=0, after=0, busy=0)))
        with self.assertRaisesRegex(ValueError, "Incomplete expert"):
            split_delay(spans, kernels[:-1], self.chunks((0, 1), (1, 2), (2, 3), (3, 4)))
        with self.assertRaisesRegex(ValueError, "outside decode"):
            split_delay(spans, kernels, [(0, 41, 10616832)])

    def test_split_dma_partition(self):
        ops = [(0, 3), (3, 10), (40, 43), (45, 50)]
        spans = [(0, 51)]
        result = split_delay(spans, ops, self.chunks((4, 14), (12, 19), (25, 28), (28, 30)))
        # Six ns already hidden. A single upload cannot cover its own work.
        self.assertEqual(result["projection_overlap"], dict(multi=0, resident_ns=10, cold_ns=8,
                                                            resident_extra_ns=4, combined_extra_ns=4))
        self.assertEqual(result["refill_s"], dict(before=0, within=6e-9, between=0, after=10e-9, busy=14e-9))
        result = split_delay(spans, ops, self.chunks((15, 17), (17, 18), (18, 19), (19, 20)) +
                             self.chunks((25, 26), (26, 27), (27, 30), (30, 35)))
        self.assertEqual(result["projection_overlap"]["combined_extra_ns"], 15)
        self.assertEqual(result["projection_overlap"]["resident_extra_ns"], 10)
        # Only four ns of upload remain after the first complete expert.
        copies = self.chunks((11, 14), (14, 17), (17, 22), (22, 27)) + self.chunks(
            (27, 28), (28, 29), (29, 30), (30, 31))
        self.assertEqual(split_delay(spans, ops, copies)["projection_overlap"]["combined_extra_ns"], 14)
        with self.assertRaisesRegex(ValueError, "Overlapping dependent"):
            split_delay(spans, [(0, 5), *ops[1:]], copies)
        self.assertEqual(result["refill_s"], dict(before=5e-9, within=0, between=5e-9, after=5e-9, busy=15e-9))
        with self.assertRaisesRegex(ValueError, "copy layout"):
            split_delay(spans, ops, [(15, 17, 10616832)])
        with self.assertRaisesRegex(ValueError, "dependent"):
            split_delay(spans, ops, self.chunks((16, 17), (17, 18), (18, 19), (19, 41)))

    def test_staged_scalar_refill_boundaries(self):
        chunk = 1 << 20
        banks = (10616832, 1327104, 5308416, 663552)
        mx = (21233664, 663552, 10616832, 331776)
        sizes = list(banks)
        for expert in (mx, banks):
            sizes.extend(min(chunk, n-i) for n in expert for i in range(0, n, chunk))
        payload = [(10+i*2, 11+i*2, n) for i, n in enumerate(sizes)]
        ops = [(0, 3), (3, 10), (200, 201), (202, 203)]
        result = split_delay([(0, 204)], ops, payload, chunk=chunk)
        self.assertEqual(result["misses"], 3)
        self.assertEqual(result["refill_s"]["between"], 2e-9)
        self.assertEqual(result["refill_s"]["within"], (len(sizes)-3)/1e9)
        for invalid in (payload[:-1], payload[1:], [*payload[:5], *payload[6:]]):
            with self.assertRaisesRegex(ValueError, "copy layout"):
                split_delay([(0, 204)], ops, invalid, chunk=chunk)

    def test_concurrent_scalar_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "probe.sqlite"
            (root / "probe").mkdir()
            row = dict(tokens=[0, 1], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32, tc_picks=[384, 384])
            run = dict(lanes=[row, row], swap_bytes=[0, 0, 0], paired_steps=0, stage_trial="two-stage-handoff-v1",
                       decode_expert_tiers=[dict(gpu=i, expert_upload_bytes=17915904, misses=1, route_misses=1) for i in range(2)])
            data = dict(tc_interleave="scalar", generate=2, runs=[run]*3)
            for path in (root, root / "probe"):
                (path / "interleaved.json").write_text(json.dumps(data))
            with closing(sqlite3.connect(db)) as con:
                con.execute("CREATE TABLE NVTX_EVENTS(start,end,globalTid,text)")
                half = ["layer", "device_attention", "decode_post"] * 24
                labels = half + ["handoff"] + half + ["head"]
                projections = []
                for thread in (1, 2):
                    for i, label in enumerate(labels):
                        start = 20 * (i + 73 * (thread - 1))
                        con.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)",
                                    (start, start+19, thread, "ifn_stage_"+label))
                        if label == "decode_post":
                            gpu = int(i > 72)
                            # Align the second lane's first layer with the first lane's layer 24.
                            for offset in ([0, 3, 10, 13] if start == 1500 else [0, 3]):
                                projections.append((start+offset, start+offset+2, gpu, 1))
                con.execute("CREATE TABLE StringIds(id,value)")
                con.execute("INSERT INTO StringIds VALUES (1,'ifn_small_exact_expert_linear')")
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId,shortName)")
                con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?)", projections)
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,srcKind,dstKind,bytes,copyKind)")
                for gpu, t in enumerate((1504, 1506)):
                    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,1,2,?,1)",
                                    [(a, b, gpu, n) for a, b, n in self.chunks(*[(i, i+1) for i in range(t, t+4)])])
                con.commit()
                result = stage_continuation(db, root)
                self.assertEqual(result["kernels"]["simultaneous_s"], 100e-9)
                self.assertEqual(result["activity_s"]["overlap"], 1e-9)
                self.assertEqual(result["devices"]["simultaneous_s"], 102e-9)
                self.assertEqual([x["early"] for x in result["split_delays"]], [1, 0])
                self.assertEqual([x["median_gap_us"] for x in result["split_delays"]], [-.001, .001])
                trial = root / "probe" / "interleaved.json"
                for key in ("route_misses", "misses"):
                    wrong = json.loads((root / "interleaved.json").read_text())
                    wrong["runs"][1]["decode_expert_tiers"][1][key] += 1
                    trial.write_text(json.dumps(wrong))
                    with self.assertRaisesRegex(ValueError, "miss count"):
                        stage_continuation(db, root)
                trial.write_text(json.dumps(data))
                con.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=1")
                con.commit()
                with self.assertRaisesRegex(ValueError, "expert uploads"):
                    stage_continuation(db, root)
                con.execute("DELETE FROM NVTX_EVENTS WHERE globalTid=1 AND text='ifn_stage_head'")
                con.commit()
                with self.assertRaisesRegex(ValueError, "callbacks"):
                    stage_continuation(db, root)

    def test_pair_projection_windows_count_concurrent_work_once(self):
        spans = [(0, 30), (32, 50)]
        events = [(4, 6, 0, None, 0), (10, 13, 0, 1, 8), (17, 20, 1, 1, 8)]
        kernels = [(1, 11), (4, 7), (9, 14), (15, 22), (32, 34)]
        self.assertEqual(pair_projection_timing(spans, events, kernels),
                         dict(before=9e-9, inside=9e-9, after=2e-9, no_upload=2e-9))
        for bad in ([(29, 33)], [(50, 60)]):
            with self.assertRaises(ValueError):
                pair_projection_timing(spans, events, bad)
        with self.assertRaises(ValueError):
            pair_projection_timing(spans, [(30, 31, 0, 1, 8)], kernels)

    def test_pair_refill_time_uses_last_finish_on_each_gpu(self):
        rows = [(2, 8, 0, 0, 6), (3, 5, 1, 1, 2), (6, 9, 1, 1, 3), (10, 11, 0, None, 0)]
        result = pair_refill_timing([(0, 11)], rows)
        self.assertEqual(result["window_s"], 7e-9)
        self.assertEqual(result["median_skew_us"], 0.001)
        self.assertEqual(result["pinned"], dict(bytes=5, cumulative_s=5e-9))
        with self.assertRaisesRegex(ValueError, "refill interval"):
            pair_refill_timing([(0, 7)], rows)
        with self.assertRaisesRegex(ValueError, "Unattributed"):
            pair_refill_timing([], rows)

    def test_profiled_corpus_requires_all_three_qualified_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "probe.sqlite"
            (root / "probe").mkdir()
            row = dict(tokens=[0, 1], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32, tc_picks=[384, 384])
            run = dict(lanes=[row, row], swap_bytes=[0, 0, 0], paired_steps=1)
            data = dict(tc_interleave="stripe", prompt_turnover=True,
                        decode_eviction="stripe-prompt-count-slru90-v1", runs=[run]*3)
            path = root / "probe" / "interleaved.json"
            (root / "interleaved.json").write_text(json.dumps(data))
            for broken in (data["runs"][:2], [run, run, dict(run, swap_bytes=[0, 1, 0])]):
                path.write_text(json.dumps(dict(data, runs=broken)))
                with self.assertRaisesRegex(ValueError, "paired replay"):
                    joint_continuation(db, root)

    def test_pair_attention_windows_count_only_exposed_waits(self):
        intervals = [(2, 9), (12, 16)]
        rows = [(0, 1, "other", 1), (2, 7, "sync", 0), (3, 6, "dense", 1),
                (9, 12, "expert", 1), (14, 16, "dma", 1)]
        stats = pair_attention_windows(intervals, rows)
        self.assertEqual(stats["active_s"], {"dense": 3e-9, "dma": 2e-9})
        self.assertAlmostEqual(stats["idle_s"]["sync"], 2e-9, places=14)
        self.assertAlmostEqual(stats["idle_s"]["outside_runtime"], 4e-9, places=14)
        for bad in ([(1, 3, "dma", 1)], [(2, 4, "dma", 1), (3, 5, "dense", 1)], []):
            with self.assertRaises(ValueError):
                pair_attention_windows(intervals, bad)

    def test_paired_trace_separates_kernel_and_copy_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "probe.sqlite"
            (root / "probe").mkdir()
            row = dict(tokens=[0, 1, 2], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32, tc_picks=[384, 384])
            run = dict(lanes=[row, row], swap_bytes=[0, 0, 0], paired_steps=2,
                       decode_expert_tiers=[dict(gpu=i, expert_upload_bytes=331776) for i in range(2)])
            data = dict(tc_interleave="joint", runs=[run, run])
            path = root / "probe" / "interleaved.json"
            path.write_text(json.dumps(data))
            (root / "interleaved.json").write_text(json.dumps(data))
            with sqlite3.connect(db) as con:
                con.execute("CREATE TABLE NVTX_EVENTS(start,end,text)")
                con.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,'ifn_pair_step')", [(1,100), (101,200)])
                con.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,'ifn_stage_joint')",
                                [(i, i+1) for base in (20, 101) for i in range(base, base+47)]
                                + [(1, 20), (148, 200)])
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId)")
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2,7,0),(4,9,1)")
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,copyKind,srcKind,dstKind,bytes)")
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (12,18,0,1,0,2,331776),(13,19,1,10,1,2,331776),(11,20,1,8,2,2,331776)")
            with unittest.mock.patch("analyze_small_campaign.analyze", return_value={}):
                result = joint_continuation(db, root)
                self.assertEqual(result["kernels_only"]["simultaneous_s"], 3e-9)
                self.assertEqual(result["uploads_only"]["simultaneous_s"], 5e-9)
                self.assertEqual(result["pair_uploads"]["exposed_s"], 7e-9)
                self.assertEqual(result["pair_uploads"]["pinned_bytes"], 331776)
                with sqlite3.connect(db) as con:
                    con.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=16 WHERE deviceId=0")
                with self.assertRaisesRegex(ValueError, "paired expert uploads"):
                    joint_continuation(db, root)
            with sqlite3.connect(db) as con:
                con.execute("DELETE FROM NVTX_EVENTS WHERE start=1")
            with self.assertRaisesRegex(ValueError, "step trace"):
                joint_continuation(db, root)
            row["tokens"][1] = 9
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "replay"):
                joint_continuation(db, root)

    def test_whole_expert_striping_cannot_split_a_single_miss(self):
        row = dict(layer=0, miss_histogram=[0, 1, 1] + [0]*6, upload_bytes=3 * 17915904)
        result = refill_bounds([row], 2)["pinned_ms_per_step"]
        self.assertAlmostEqual(result["balanced_whole"], 2 * result["single"] / 3)
        self.assertLess(result["split"], result["balanced_whole"])
        with self.assertRaisesRegex(ValueError, "payload"):
            refill_bounds([dict(row, upload_bytes=0)], 2)
        with self.assertRaisesRegex(ValueError, "histogram"):
            refill_bounds([row], 3)

    def test_staged_decode_trace_checks_bank_tails_and_direct_uploads(self):
        chunk = 1 << 20
        nv, mx = 17915904, 32845824
        tiers = [dict(expert_upload_bytes=nv, pinned_upload_bytes=0, staged_upload_bytes=nv,
                      mxfp8_upload_bytes=0, mxfp8_pinned_upload_bytes=0),
                 dict(expert_upload_bytes=mx, pinned_upload_bytes=mx, staged_upload_bytes=0,
                      mxfp8_upload_bytes=mx, mxfp8_pinned_upload_bytes=mx)]
        sizes = [chunk]*16 + [65536, 131072, 278528, 663552]
        rows = [(0, 1, 0, 1, n) for n in sizes]
        rows += [(1, 2, 1, 1, n) for n in (21233664, 663552, 10616832, 331776)]
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId)")
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,srcKind,bytes,copyKind,dstKind)")
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,1,2)", rows)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0,1,0,1,92160,1,2)")
            whole = [(0, 1, 0, 1, nv), (1, 2, 1, 1, mx)]
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,1,2)", whole)
            self.assertCountEqual(expert_events(db, (0, 2), whole=True), whole)
            events = expert_events(db, (0, 2), staged=True)
            self.assertCountEqual(list(checked_stage_events(events, tiers, chunk)), rows)
        for replacement in ([], [(1, 2, 1, 1, 165888)]*2, [(1, 2, 1, 0, 331776)], [(1, 2, 0, 1, 331776)]):
            with self.assertRaises(ValueError):
                list(checked_stage_events(rows[:-1] + replacement, tiers, chunk))
        with self.assertRaises(ValueError):
            list(checked_stage_events(rows, tiers, chunk // 2))

    def test_scalar_fallback_extends_only_the_previous_layer(self):
        rows = [(0, 1, "ifn_stage_decode_post")]
        rows.extend((i, i+1, "ifn_stage_routed") for i in range(1, 9))
        rows.extend([(10, 11, "ifn_stage_device_convolution"), (12, 14, "ifn_stage_decode_post")])
        self.assertEqual(scalar_post_spans(rows), [(0, 11), (12, 14)])
        for broken in (rows[1:], rows[:-2], rows[:8] + rows[9:], rows[:2] + rows[1:]):
            with self.assertRaises(ValueError):
                scalar_post_spans(broken)

    def test_stripe_start_skew_retains_gaps_and_counts_only_dual_refills(self):
        dma = [(1, 3, 0), (2, 4, 0), (5, 6, 1), (7, 9, 0), (10, 11, 1),
               (12, 14, 1), (15, 16, 0), (17, 18, 1), (20, 25, 1)]
        windows = list(stripe_post_windows([(0, 11), (12, 19), (20, 26)],
                                           [(a, b) for a, b, _ in dma]))
        # First callback shrinks from 10 to 8. GPU 1 leads in the
        # second, whose critical stripe already starts first.
        self.assertEqual(stripe_start_skew(windows, dma),
                         dict(single=1, dual=2, gpu1_first=1, median_gpu1_delay_us=0.0005,
                              dual_s=16e-9, aligned_savings_s=2e-9))
        self.assertIsNone(stripe_start_skew(windows[-2:], dma[-1:])["median_gpu1_delay_us"])
        for bad in [dma[1:], dma[:-1], dma + [(27, 30, 0)], dma[::-1],
                    [(1, 4, 2)] + dma[1:], [(1, 12, 0)] + dma[1:]]:
            with self.assertRaises(ValueError):
                stripe_start_skew(windows, bad)

    def test_optional_stripe_costs_partition_and_reject_bad_markers(self):
        posts = [(i, i + 8) for i in range(0, 480, 10)]
        windows = list(stripe_post_windows(posts, [(3, 5)]))
        marks = [(a + i, a + i + 2, k) for a, _ in posts
                 for i, k in ((1, "dispatch"), (3, "cache"), (5, "join"))]
        marks.extend([(480, 485, "hash"), (485, 490, "greedy")])

        def analyze(markers):
            ranges = stripe_cost_ranges([(0, 500)], posts, windows, markers)
            return stage_activity(ranges, [(2, 5), (3, 6)], 0, 500)

        result = analyze(marks)
        self.assertEqual(result["resident_cache"]["calls"], 47)
        self.assertEqual(result["upload_cache"]["idle_s"], 0)
        self.assertEqual(result["hash"]["idle_s"], 5e-9)
        self.assertAlmostEqual(sum(v["idle_s"] for v in result.values()) * 1e9, 496)
        for bad in (marks[1:], marks + marks[-1:], marks[:-1] + [(483, 490, "greedy")],
                    [(1, 4, "dispatch")] + marks[1:], marks[:-1] + [(485, None, "greedy")]):
            with self.assertRaises(ValueError):
                analyze(bad)

    def test_stripe_post_windows_count_concurrent_devices_once(self):
        spans = [(1, 11), (12, 14), (15, 20)]
        copies = [(3, 9), (4, 6), (15, 20)]
        windows = list(stripe_post_windows(spans, copies))
        self.assertEqual(windows, [(1, 3, "lead"), (3, 9, "refill"), (9, 11, "drain"),
                                   (12, 14, "no_upload"), (15, 20, "refill")])
        stats = stage_activity(windows, sorted(copies + [(2, 5), (10, 11)]), 0, 20)
        self.assertEqual(stats["refill"]["idle_s"], 0)
        self.assertEqual(stats["no_upload"]["idle_s"], 2e-9)
        for invalid in ([(0, 2)], [(10, 12)], [(11, 12)], [(21, 22)]):
            with self.assertRaises(ValueError):
                list(stripe_post_windows(spans, invalid))

    def test_peer_gate_projection_and_return_boundaries(self):
        windows = [(i, i + 99) for i in range(0, 4800, 100)]
        for packed in (True, False):
            size = 27840 if packed else 24576
            launches, copies = [], []
            for i, (t, _) in enumerate(windows):
                owner = int(i >= 24)
                launches.extend([(t + 2, t + 10, 1 - owner, 1740 if packed else 1536),
                                 (t + 3, t + 5, owner, 256), (t + 6, t + 8, owner, 256),
                                 (t + 9, t + 30, owner, 1536)])
                if not packed:
                    launches.extend([(t + 31, t + 40, owner, 192), (t + 60, t + 70, owner, 12)])
                launches.append((t + 80, t + 90, owner, 0))
                copies.extend([(t + 12, t + (35 if owner else 20), 1 - owner, 2, size),
                               (t + 50, t + 55, owner, 10, size)])
            result = gate_schedule(windows, launches, copies, packed)
            self.assertEqual(result["entry_to_key_ms"], 144e-6)
            self.assertEqual(result["key_to_query_end_ms"], 1296e-6)
            self.assertEqual(result["key_ahead"], 0)
            self.assertEqual(result["median_key_lead_us"], -0.001)
            for bad in [(0, 1, 1, 256), (4, 7, 0, 256), (8, 11, 0, 256)]:
                with self.assertRaises(ValueError):
                    gate_schedule(windows, launches[:2] + [bad] + launches[3:], copies, packed)
            first = [(0, 1, 0, 256), launches[0]] + launches[2:]
            self.assertEqual(gate_schedule(windows, first, copies, packed)["key_ahead"], 1)
            self.assertEqual(result["median_slack_us"], 0.0025)
            self.assertEqual(result["late_returns"], 24)
            self.assertEqual(result["local_side_ms"], 0 if packed else 912e-6)
            self.assertEqual(result["query_end_to_clip_ms"], 2400e-6)
            for broken in (copies[1:], [(12, 20, 0, 2, size)] + copies[1:],
                           [(12, 51, 1, 2, size)] + copies[1:], [(12, 20, 1, 2, 1)] + copies[1:]):
                with self.assertRaises(ValueError):
                    gate_schedule(windows, launches, broken, packed)
            with self.assertRaises(ValueError):
                gate_schedule(windows, launches, copies, not packed)
            with self.assertRaises(ValueError):
                gate_schedule(windows, launches[1:] + launches[:1], copies, packed)

    def test_resident_balance_keeps_layer_mix_and_excludes_missing_controls(self):
        # Unequal starts, one device only, and a layer with no balanced control.
        samples = [(0, 4, [(1, 8), (2, 9)]), (0, 8, [(11, 23)]),
                   (1, 2, [(30, 34), (32, 39)]), (2, 4, [(40, 50), (41, 46)]),
                   (2, 3, [(51, 56), (52, 60)])]
        self.assertEqual(resident_balance(samples),
                         dict(observed_s=48e-9, aligned_s=44e-9, equal_work_s=32.5e-9,
                              matched_calls=4, matched_savings_s=3e-9))

    def test_graph_shapes_split_at_owner_refill_and_step_boundaries(self):
        steps = [(0, 480), (480, 960)]
        posts = [(a, a + 9) for a in range(0, 960, 10)]
        windows = [(a, b, "refill" if a == 10 else "no_upload") for a, b in posts]
        grids = []
        for a, _ in posts:
            # At the second step's first layer, move one pick to GPU 0.
            n = 5 if a == 480 else 4
            for gpu, x, y in ((0, 2304, n), (1, 8 - n, 2304)):
                for offset in (1, 4):
                    grids.append((a + offset, a + offset + 2, gpu, x, y, 1))
        def analyze(rows, peer=383):
            return resident_graph_shapes(steps, posts, windows, rows, 24, peer)

        partitions, result = analyze(grids)
        self.assertEqual(partitions, {a: 5 if a == 480 else 4 for a, _ in posts if a != 10})
        self.assertEqual(result.pop("balance"),
                         dict(observed_s=475e-9, aligned_s=475e-9, equal_work_s=475e-9,
                              matched_calls=95, matched_savings_s=0.0))
        self.assertEqual(result, dict(full_steps=1, resident_runs={1: 1, 22: 1, 24: 3},
                                      resident_gpu0_picks={4: 94, 5: 1},
                                      adjacent_resident=47, same_partition=46))
        for bad in (grids[1:], grids[2:], grids + grids[-1:],
                    [(1, 5, 0, 2304, 4, 1)] + grids[1:],
                    [(1, 2, 0, 2304, 3, 1)] + grids[1:],
                    [(1, 2, 0, 2304, 4, 2)] + grids[1:]):
            with self.assertRaises(ValueError):
                analyze(bad)
        with self.assertRaises(ValueError):
            analyze(grids, 384)

    def test_resident_stripe_uses_last_finishing_device_and_skips_refills(self):
        windows = [(0, 3, "refill"), (3, 19, "no_upload")]
        select = "ifn_small_select_resident"
        linear = "ifn_small_exact_expert_linear"
        reduce = "ifn_small_accumulate_selected"
        events = [(1, 2, linear), (4, 6, select), (7, 13, linear), (9, 11, linear), (15, 16, reduce)]
        spans = list(resident_stripe_phases(windows, events))
        self.assertEqual(spans, [(3, 6, "route"), (6, 7, "submit"), (7, 13, "project"),
                                 (13, 15, "return"), (15, 19, "finish")])
        stats = stage_activity(spans, [(a, b) for a, b, _ in events], 0, 19)
        self.assertEqual(stats["project"]["idle_s"], 0)
        for bad in (events[:-1], events + [events[-1]], events[:-1] + [(12, 14, reduce)],
                    events[:-1] + [(15, 20, reduce)], events[:2] + events[-1:]):
            with self.assertRaises(ValueError):
                list(resident_stripe_phases(windows, bad))

    def test_unmapped_scalar_peer_payload_requires_both_legs(self):
        size = 570281236
        self.assertEqual(scalar_stripe_handoff([(1, size), (2, size)], 127, 24181), size)
        for legs in ([(1, size)], [(1, size), (2, size-4)], [(1, size*2), (2, size*2)]):
            with self.assertRaisesRegex(ValueError, "peer traffic"):
                scalar_stripe_handoff(legs, 127, 24181)

    def test_scalar_dense_accounting_uses_unpadded_head(self):
        grids = [(x, 1, 128, 2 * n, 2_000_000) for x, n in (
            (1536, 96), (1152, 48), (50015, 1), (256, 96), (192, 48), (96, 48), (12, 48), (8, 16))]
        rows = scalar_dense_traffic(grids, 2)
        self.assertEqual(sum(r["weight_bytes_per_step"] for r in rows.values()), 11438991360)
        self.assertEqual(rows["head"]["effective_gb_s"], 200058 * 4608 * 2 / 1e6)
        for invalid in (grids[:-1], grids + grids[:1], grids[:-1] + [(8, 1, 128, 31, 1)]):
            with self.assertRaises(ValueError):
                scalar_dense_traffic(invalid, 2)

    def test_scalar_split_timing_requires_both_products_per_half(self):
        spans = [(100 * i, 100 * i + 99) for i in range(41)]
        products = [(start + j, start + j + 5) for start in (0, 4000) for j in (0, 10, 70, 80)]
        events = [(11, 20, 0, 1, 100), (4020, 4030, 1, 1, 100)]
        layers = [dict(miss_histogram=[0, int(i in (0, 40))] + [0] * 7) for i in range(48)]
        rows = scalar_split_timing(spans, events, products, layers)
        self.assertEqual(rows["nvfp4"]["dma_before_finish"], 1)
        self.assertEqual(rows["nvfp4"]["median_gap_us"], -0.004)
        self.assertEqual(rows["nvfp4"]["resident_window_s"], 15e-9)
        self.assertEqual(rows["mxfp8"]["late_s"], 5e-9)
        for incomplete in (products[:-1], products + [(4200, 4205)]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                scalar_split_timing(spans, events, incomplete, layers)

    def test_scalar_refills_separate_upload_exposure_and_hit_cost(self):
        spans = [(10*i, 10*i + 8) for i in range(96)]
        spans[48] = (480, 490)
        steps = [(0, 480), (480, 960)]
        nv, mx = 17915904, 32845824
        tiers = [dict(expert_upload_bytes=nv, misses=1, route_misses=1),
                 dict(expert_upload_bytes=2*mx, misses=2, route_misses=2)]
        events = [(405, 407, 1, 0, mx), (480, 484, 0, None, 0),
                  (482, 488, 0, 1, nv), (881, 882, 1, 0, mx)]
        rows = scalar_refills(steps, spans, events, tiers, 24)
        self.assertEqual(rows[0]["miss_histogram"], [1, 1] + [0]*7)
        self.assertEqual(rows[40]["miss_histogram"], [0, 2] + [0]*7)
        self.assertEqual(rows[0]["excess_s"], 2e-9)
        self.assertEqual(rows[0]["exposed_s"], 4e-9)
        self.assertEqual(rows[0]["overlap_s"], 2e-9)
        self.assertEqual(rows[39]["hit_calls"], 2)
        self.assertIsNone(rows[40]["excess_s"])
        with self.assertRaisesRegex(ValueError, "Incomplete scalar layer"):
            scalar_refills(steps, spans[:-1], events, tiers, 24)
        with self.assertRaisesRegex(ValueError, "owning layer"):
            scalar_refills(steps, spans, [(1, 3, 1, 1, nv)], tiers, 24)
        with self.assertRaisesRegex(ValueError, "payload"):
            scalar_refills(steps, spans, [(1, 3, 0, 1, mx)], tiers, 24)
        with self.assertRaisesRegex(ValueError, "cache counters"):
            scalar_refills(steps, spans, events[:-1], tiers, 24)

    def test_fresh_trace_requires_ordered_prefix_of_full_solo_panel(self):
        prompts = [[i, 42] for i in range(7)]
        control = dict(continuation="scalar-stripe-v1", prompt_turnover=True, prompts=prompts)
        trial = dict(control, prompts=prompts[:2])
        self.assertTrue(check_continuation_panel(trial, control, 2, 7, True, False))
        self.assertEqual(len(control["prompts"]), 7)
        for candidate in (prompts[1::-1], prompts[1:3], prompts[0:3:2], prompts[:1]):
            with self.assertRaises(ValueError):
                check_continuation_panel(dict(trial, prompts=candidate), control, 2, 7, True, False)
        for changes in (dict(continuation="scalar-layer-owner-v1"), dict(prompt_turnover=False)):
            with self.assertRaises(ValueError):
                check_continuation_panel(dict(trial, **changes), dict(control, **changes), 2, 7, True, False)
        for panel in (prompts[:2], prompts[:-1] + prompts[:1]):
            with self.assertRaises(ValueError):
                check_continuation_panel(trial, dict(control, prompts=panel), 2, len(panel), True, False)
        for args in ((1, 7, True, False), (2, 6, True, False), (2, 7, False, False), (2, 7, True, True)):
            with self.assertRaises(ValueError):
                check_continuation_panel(trial, control, *args)

    def test_warm_decode_checks_both_histories_range_and_device_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "probe.sqlite"
            (root / "probe").mkdir()
            row = dict(tokens=[0, 1], decode_seconds=[0.1],
                       logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                       tc_picks=[384, 384], prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                       decode_expert_tiers=[dict(gpu=i, expert_upload_bytes=10616832*i) for i in range(2)])
            data = dict(prompts=[[2, 3]], continuation="scalar-layer-owner-v1", runs=[row, row])
            path = root / "probe" / "generation.json"
            path.write_text(json.dumps(data))
            (root / "generation.json").write_text(json.dumps(data))
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("CREATE TABLE NVTX_EVENTS(start,end,text)")
                con.execute("INSERT INTO NVTX_EVENTS VALUES (1,12,'ifn_warm_decode'),(2,11,'ifn_scalar_step')")
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId)")
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,copyKind,srcKind,dstKind,bytes)")
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (4,8,0)")
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (3,6,1,1,1,2,10616832)")
            with unittest.mock.patch("analyze_small_campaign.analyze", return_value={}):
                result = continuation(db, root, warm=True)
                self.assertTrue(result["matched_upload_bytes"])
                self.assertEqual(result["uploads"]["overlap_s"], 2e-9)
                self.assertEqual(result["uploads"]["exposed_s"], 1e-9)
                self.assertEqual(result["overlap"]["devices"][1]["exposed_s"], 3e-9)
                changed = json.loads(json.dumps(data))
                changed["runs"][1]["decode_expert_tiers"][1]["expert_upload_bytes"] = 0
                (root / "generation.json").write_text(json.dumps(changed))
                replay = continuation(db, root, warm=True)
                self.assertFalse(replay["matched_upload_bytes"])
                self.assertEqual(replay["upload_delta_bytes"], [0, 10616832])
            for i in range(2):
                wrong = json.loads(json.dumps(data))
                wrong["runs"][i]["tokens"][0] += 1
                path.write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError, "replay"):
                    continuation(db, root, warm=True)
            path.write_text(json.dumps(data))
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET deviceId=0")
            with self.assertRaisesRegex(ValueError, "expert uploads"):
                continuation(db, root, warm=True)
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("UPDATE NVTX_EVENTS SET end=9 WHERE text='ifn_warm_decode'")
            with self.assertRaisesRegex(ValueError, "decode range"):
                continuation(db, root, warm=True)

    def test_exact_replay_step_partition_and_missing_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "probe.sqlite"
            (root / "probe").mkdir()
            row = dict(tokens=list(range(130)), decode_seconds=[0.1]*129,
                       logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                       tc_picks=[384, 384], prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0])
            data = dict(continuation="scalar-layer-owner-v1", runs=[row])
            path = root / "probe" / "generation.json"
            path.write_text(json.dumps(data))
            (root / "generation.json").write_text(json.dumps(dict(data, runs=[row, row])))
            with sqlite3.connect(db) as con:
                con.execute("CREATE TABLE NVTX_EVENTS(start,end,text)")
                con.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,'ifn_scalar_step')",
                                [(i*20, i*20+10) for i in range(129)])
            with unittest.mock.patch("analyze_small_campaign.analyze", return_value={}) as analyze:
                spans = continuation(db, root)
                self.assertEqual([(s["first"], s["last"]) for s in spans], [(1,63), (64,127), (128,129)])
                self.assertEqual(analyze.call_args.args[1], (2540, 2570))
            with sqlite3.connect(db) as con:
                con.execute("DELETE FROM NVTX_EVENTS WHERE start=0")
            with self.assertRaisesRegex(ValueError, "step trace"):
                continuation(db, root)
            row["logits_sha256"] = "ee"*32
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "replay"):
                continuation(db, root)


class Corpus(unittest.TestCase):
    def test_order_and_truncation(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [Mock(ids=[i, 1, 2]) for i in range(4)]
        inputs = corpus_inputs(tokenizer, 2)
        self.assertEqual(list(inputs), ["c", "docs", "python", "cuda"])
        self.assertEqual(list(inputs.values()), [[i, 1] for i in range(4)])
        for call in tokenizer.encode.call_args_list:
            self.assertTrue(call.args[0])
            self.assertEqual(call.kwargs, {"add_special_tokens": False})

    def test_reject_short_and_duplicate_prefixes(self):
        for ids in ([1], [1, 2, 4]):
            tokenizer = Mock()
            tokenizer.encode.side_effect = [Mock(ids=[1, 2, 3]), Mock(ids=ids)]
            with self.assertRaisesRegex(ValueError, "docs"):
                corpus_inputs(tokenizer, 2)


class Occupancy(unittest.TestCase):
    def test_layer_major_uploads(self):
        rows = [dict() for _ in range(144)]
        label_uploads(rows, 21800, 8192)
        self.assertEqual(rows[96], dict(layer=32, window=0, offset=0, positions=8192))
        self.assertEqual(rows[-1], dict(layer=47, window=2, offset=16384, positions=5416))
        label_uploads(rows, 16385, 8192)
        self.assertEqual(rows[1]["positions"], 8191)
        self.assertEqual(rows[2]["positions"], 2)
        with self.assertRaises(ValueError):
            label_uploads(rows[:-1], 16385, 8192)

    def test_refill_suffix_peer_overlap(self):
        posts = [(i, i + 99) for i in range(0, 4800, 100)]
        unit = sum(expert_layouts()[0])
        events = [(4, 10, 0, 1, unit), (6, 16, 1, 1, unit), (25, 30, 1, 1, unit)]
        products = [(1, 2, 0, 5), (2, 3, 0, 5), (12, 21, 0, 1), (23, 28, 0, 1),
                    (31, 37, 1, 2), (39, 43, 1, 2)]
        for a, _ in posts[1:]:
            products.extend([(a, a + 1, 1, 8), (a + 2, a + 3, 1, 8)])
        self.assertEqual(refill_suffix(posts, events, products),
                         dict(refills=1, dual=1, early=1, gap_ns=0, tail_ns=13, overlap_ns=7))
        for bad in (events[:-1], [(4, 13, 0, 1, unit), *events[1:]],
                    [(4, 10, 0, 0, unit), *events[1:]], [*events, (4900, 4901, 1, 1, unit)]):
            with self.assertRaises(ValueError):
                refill_suffix(posts, bad, products)
        for bad in (products[:-1], products[1:], [*products[:3], (23, 28, 0, 2), *products[4:]]):
            with self.assertRaises(ValueError):
                refill_suffix(posts, events, bad)

    def test_refill_start_first_query_on_either_device(self):
        spans = [(0, 5, "no_upload"), (5, 15, "lead"), (15, 20, "refill"), (24, 30, "lead")]
        queries = [(9, 12), (10, 11), (16, 17), (25, 32)]
        self.assertEqual(list(refill_start(spans, [3, 7, 25], queries)),
                         [(5, 7, "select"), (7, 9, "until_query"), (9, 12, "query"),
                          (12, 15, "until_dma"), (24, 25, "select"), (25, 30, "query")])
        for bad in ([7], [7, 8, 25], [7, 30]):
            with self.assertRaises(ValueError):
                list(refill_start(spans, bad, queries))
        for bad in (queries[:-1], [(6, 8)], [(9, 7)], list(reversed(queries))):
            with self.assertRaises(ValueError):
                list(refill_start(spans, [7, 25], bad))

    def test_decode_layer_order(self):
        steps = [(0, 480)]
        layers = [(i, i + 1) for i in range(0, 480, 10)]
        attention = [(i + 2, i + 5) for i, _ in layers]
        posts = [(i + 6, i + 9) for i, _ in layers]
        spans = list(decode_boundaries(steps, layers, attention, posts))
        self.assertEqual(spans[-3:], [(470, 472, "prepare_attention"), (472, 475, "attention"),
                                     (475, 476, "prepare_post")])
        for bad in (posts[:-1], posts[1:] + posts[:1], posts[:-1] + [(476, 481)]):
            with self.assertRaises(ValueError):
                list(decode_boundaries(steps, layers, attention, bad))

    def test_decode_submission_union(self):
        # The second launch is inside its API while the first is queued.
        # API exit after device start cannot extend reported idle.
        events = [(5, 7, 1, 3), (10, 12, 4, 11), (11, 13, 10, 11)]
        rows = decode_gaps((0, 14), [(0, 6, "a"), (6, 14, "b")], events)
        self.assertEqual(rows["a"], dict(idle_ns=5, unissued_ns=1, in_api_ns=2, returned_ns=2))
        self.assertEqual(rows["b"], dict(idle_ns=4, unissued_ns=1, in_api_ns=3, returned_ns=0))
        for bad in [[], [(3, 5, 4, 5)], [(3, 5, 2, 1)], [(1, 15, 0, 2)]]:
            with self.assertRaises(ValueError):
                decode_gaps((0, 14), [], bad)

    def test_unissued_owner_overlap(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE NVTX_EVENTS(text,globalTid);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid,start,end,nameId);
                CREATE TABLE StringIds(id,value);
                INSERT INTO NVTX_EVENTS VALUES('ifn_scalar_step',7),('ifn_scalar_step',7);
                INSERT INTO StringIds VALUES(1,'cudaStreamSynchronize_v3020'),
                    (2,'cudaMalloc_v3020'),(3,'cudaEventRecord_v3020');
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                    (7,1,4,1),(7,3,7,2),(7,6,9,3),(8,0,14,1);
            """)
            # Device activity begins at 11, but its API entered at 8.
            # The worker on thread 8 contributes no owner time.
            calls = owner_calls(db, (0, 14))
            rows = decode_gaps((0, 14), [(0, 14, "step")], [(11, 12, 8, 10)], calls)
            self.assertEqual(rows["step"], dict(idle_ns=13, unissued_ns=10, in_api_ns=2,
                             returned_ns=1, sync_ns=3, memory_ns=3, other_api_ns=1,
                             outside_owner_api_ns=3))
            db.execute("INSERT INTO NVTX_EVENTS VALUES('ifn_scalar_step',8)")
            with self.assertRaises(ValueError):
                owner_calls(db, (0, 14))
        with self.assertRaises(ValueError):
            decode_gaps((0, 3), [], [(1, 2, 0, 1)], [(1, 4, "cudaMalloc")])

    def test_decode_correlation_per_process_and_staged_peer_copy(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid,correlationId,start,end);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,start,end);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(globalPid,correlationId,start,end);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,7,0,2),(16777217,7,1,3);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,7,3,7);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(16777216,7,4,5),(16777216,7,6,8);
            """)
            self.assertCountEqual(decode_events(db, (0, 9)), [(3, 7, 0, 2), (4, 5, 1, 3), (6, 8, 1, 3)])
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,8,2,4)")
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                list(decode_events(db, (0, 9)))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(2,7,1,2)")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                list(decode_events(db, (0, 9)))

    def test_launch_boundaries(self):
        # Overlapping copies count once. The second launch returns
        # after its kernel starts, inside a gap in the first stream.
        copies = [(0, 7, 0, 64), (5, 14, 1, 64)]
        kernels = [(5, 7, 1, 3), (10, 12, 8, 11)]
        parts = submission_gaps((0, 14), copies, kernels)
        for key, ns in dict(exposed_s=10, no_launch_s=4, launching_s=4, returned_s=2).items():
            self.assertAlmostEqual(parts[key] * 1e9, ns)
        with self.assertRaises(ValueError):
            submission_gaps((0, 14), copies, [(3, 5, 4, 5)])

    def test_overlap(self):
        rows = [(0, 8, 0), (1, 3, 0), (2, 9, 1), (4, 10, 0), (11, 12, 1)]
        self.assertEqual(utilization(rows, 0, 13), dict(active_s=[10e-9, 8e-9], simultaneous_s=7e-9))

    def test_callback_attribution(self):
        ranges = [(1, 3, "a"), (4, 6, "a"), (6, 8, "b")]
        result = stage_activity(ranges, [(2, 5), (3, 4), (4, 7), (9, 10)], 0, 10)
        self.assertEqual(result["a"], dict(calls=2, wall_s=4e-9, idle_s=1e-9))
        self.assertEqual(result["before_a"]["idle_s"], 1e-9)
        self.assertEqual(result["b"]["idle_s"], 1e-9)
        self.assertEqual(result["tail"]["idle_s"], 1e-9)
        with self.assertRaises(ValueError):
            stage_activity(ranges[::-1], [], 0, 10)
        with self.assertRaises(ValueError):
            stage_activity(ranges, [(9, 10), (2, 3)], 0, 10)

    def test_stage_bytes(self):
        ranges = [(2, 5, "a"), (5, 6, "b"), (8, 10, "a")]
        copies = [(0, 2, 1, 0, 2, 40), (1, 3, 1, 0, 2, 2), (2, 5, 2, 2, 0, 80),
                  (3, 6, 10, 2, 2, 13), (5, 6, 10, 1, 2, 9), (7, 8, 1, 0, 2, 7),
                  (8, 9, 2, 2, 0, 3), (10, 12, 8, 2, 2, 6)]
        self.assertEqual(stage_transfers(ranges, copies, 0, 12), dict(
            before_a=dict(h2d=47), a=dict(d2h=83), b=dict(h2d=9),
            crossing=dict(h2d=2, peer=13), tail=dict(d2d=6)))
        for spans, events in [(ranges[::-1], copies), (ranges, copies[::-1]),
                              (ranges, [(0, 13, 1, 0, 2, 12)])]:
            with self.assertRaises(ValueError):
                stage_transfers(spans, events, 0, 12)

    def test_expert_upload_union(self):
        spans = [(2, 12), (12, 22)]
        events = [(0, 2, None, 0), (2, 7, 0, 30), (3, 8, 1, 50),
                  (5, 9, None, 0), (6, 12, None, 0), (12, 18, 1, 100)]
        self.assertEqual(expert_uploads(spans, events), [
            dict(pageable_bytes=30, pinned_bytes=50, exposed_s=3e-9, overlap_s=3e-9),
            dict(pageable_bytes=0, pinned_bytes=100, exposed_s=6e-9, overlap_s=0)])
        for bad in [[(1, 3, None, 0)], [(9, 13, 1, 100)], [(2, 9, 2, 90)], events[1::-1]]:
            with self.assertRaises(ValueError):
                expert_uploads(spans, bad)

    def test_expert_copy_and_compute_on_distinct_devices(self):
        events = [(1, 8, 0, 1, 70), (2, 6, 1, None, 0), (4, 9, 1, 0, 50),
                  (5, 7, 0, None, 0), (5, 6, 0, 1, 10)]
        windows, overlap = expert_overlap([(1, 10)], iter(events))
        self.assertEqual(windows, [dict(pinned_bytes=80, pageable_bytes=50, exposed_s=3e-9, overlap_s=5e-9)])
        self.assertEqual(overlap["devices"], [
            dict(pinned_bytes=80, pageable_bytes=0, exposed_s=5e-9, overlap_s=2e-9),
            dict(pinned_bytes=0, pageable_bytes=50, exposed_s=3e-9, overlap_s=2e-9)])
        self.assertAlmostEqual(overlap["simultaneous_upload_s"], 4e-9, places=15)
        with self.assertRaises(ValueError):
            expert_overlap([(1, 10)], [(1, 3, 2, 1, 100)])

    def test_striped_gaps_exclude_overlapping_work(self):
        width = 4608 * 4
        rows = [(0, 1, "d2h", 136), (2, 4, "kernel", 0), (3, 5, "h2d", 12),
                (6, 8, "peer", 2 * width), (8, 9, "peer", 136), (11, 12, "peer", 12),
                (12, 16, "peer", 3 * width), (13, 15, "kernel", 0)]
        self.assertEqual(striped_handoff(rows), dict(route_gap_ns=2, return_ns=4, exposed_return_ns=2,
                                                    input_bytes=2 * width, return_bytes=3 * width))
        for bad in (rows[1:], rows[:-2], rows[:1] + rows, rows[:5] + [(11, 12, "peer", 8)] + rows[6:]):
            with self.assertRaises(ValueError):
                striped_handoff(bad)

    def test_striped_prefetch_may_cross_only_start(self):
        rows = [(0, 3, 1, 0, 2, 128), (0, 1, 1, 0, 2, 48), (3, 4, 2, 2, 0, 68),
                (5, 6, 10, 2, 2, 18432), (6, 7, 10, 2, 2, 68),
                (7, 9, 10, 2, 2, 18432)]
        with self.assertRaises(ValueError):
            striped_summary([(1, 10)], rows, True)
        result = striped_summary([(1, 10)], rows, True, True)
        self.assertEqual(result["return_bytes"], 18432)
        with self.assertRaises(ValueError):
            striped_summary([(1, 10)], rows + [(9, 12, 1, 0, 2, 128)], True, True)

    def test_striped_partial_sum_extent(self):
        width = 4608 * 4
        rows = [(0, 1, "d2h", 136), (6, 8, "peer", 2 * width), (8, 9, "peer", 136),
                (12, 16, "peer", 2 * width)]
        self.assertEqual(striped_handoff(rows, True)["return_bytes"], 2 * width)
        with self.assertRaises(ValueError):
            striped_handoff(rows)
        with self.assertRaises(ValueError):
            striped_handoff(rows[:-1] + [(12, 16, "peer", 3 * width)], True)

    def test_device_idle(self):
        intervals = [(1, 6, "copy"), (2, 4, "device"), (3, 5, "device"),
                     (5, 8, "free"), (8, 10, "free")]
        events = sorted(event for a, b, name in intervals for event in [(a, 1, name), (b, -1, name)])
        self.assertEqual(idle_attribution(events, 0, 12),
                         dict(copy=1e-9, free=4e-9, outside_runtime=3e-9, multiple_runtime=1e-9))
        with self.assertRaises(ValueError):
            idle_attribution(events[:-1], 0, 12)

    def test_peer(self):
        self.assertEqual(direction(10, 1, 2), "h2d")
        self.assertEqual(direction(10, 2, 2), "peer")
        with self.assertRaises(ValueError):
            direction(10, 3, 2)


class LongTrace(unittest.TestCase):
    def test_unmapped_stripe_order_and_owner(self):
        for layer, owner in ((23, 0), (24, 1)):
            upload = dict(layer=layer, positions=3)
            payload = 3 * 4608 * 4
            legs = [(owner, payload), (owner, 3 * 68), (1 - owner, payload)]
            check_stripe_legs(legs, upload)
            for bad in (legs[:-1], legs[::-1], legs + legs, [legs[0], (owner, 68), legs[2]]):
                with self.assertRaises(ValueError):
                    check_stripe_legs(bad, upload)

    def test_unmapped_peer_transfers(self):
        src = (1, 123, "cudaMemcpyPeerAsync_v4000", 0, 2, 100)
        dst = (1, 123, "cudaMemcpyPeerAsync_v4000", 1, 1, 100)
        raw = dict(h2d=170, d2h=120, d2d=12, peer=5)
        self.assertEqual(logical_traffic([dst, src], raw), dict(h2d=70, d2h=20, d2d=12, peer=105))
        for bad in ([src], [src, src], [dst, src, dst], [src, (2, *dst[1:])],
                    [src, (*dst[:-1], 97)], [(1, 123, None, 0, 2, 100), dst]):
            with self.assertRaises(ValueError):
                logical_traffic(bad, raw)
        with self.assertRaises(ValueError):
            logical_traffic([src, dst], dict(h2d=99, d2h=100))


    def test_partition_counts_simultaneous_work_once(self):
        rows = [(2, 8, 0, "up"), (3, 5, 0, "up"), (5, 10, 1, "down"), (6, 8, 0, "scatter")]
        cells = kernel_partition((0, 12), rows, [(1, 6), (4, 7)])
        self.assertEqual({(c["gpu0"], c["gpu1"], c["copy"]): c["ns"] for c in cells}, {
            ("", "", False): 3, ("", "", True): 1, ("up", "", True): 3,
            ("up", "down", True): 1, ("scatter+up", "down", True): 1,
            ("scatter+up", "down", False): 1, ("", "down", False): 2})
        for bad in ([(0, 5, 2, "up")], [(2, 13, 0, "up")], [(4, 3, 0, "up")], []):
            with self.assertRaises(ValueError):
                kernel_partition((0, 12), bad, [])

    def test_tc_groups_validate_stream_shape_and_coverage(self):
        def group(device, name, grid, count=65):
            def row(kernel, x, y=1):
                return kernel, device, 14, x, y, 100
            gemm = row("nvjet_sm120_hss_mma_64x64x64_6", 8 * ((count + 63) // 64), 9)
            return [row("ifn_tc_gather", count), row(name, grid), gemm, row("ifn_tc_swiglu", 9 * count),
                    row(name, grid // 2), gemm, row("ifn_tc_scatter", count)]

        for grid in (5184, 10368):
            rows = group(0, "ifn_tc_unpack", grid) * 320 + group(1, "ifn_mx_expand", 10368) * 64
            timeline = []
            timed = [(*row, i * 120) for i, row in enumerate(rows)]
            groups = tc_projections(timed, 65, timeline=timeline)
            self.assertEqual(groups, tc_projections(rows, 65))
            self.assertEqual(len(timeline), len(rows))
            self.assertEqual(timeline[2], (240, 340, 0, "nvfp4_up"))
            self.assertEqual(timeline[-2][-1], "mxfp8_down")
            mx, nv = groups
            self.assertEqual((nv["groups"], nv["max_rows"], mx["picks"]), (320, 128, 64 * 65))
            with self.assertRaises(ValueError):
                tc_projections(rows[:-7], 65)
            with self.assertRaises(ValueError):
                tc_projections(rows[:-1], 65)
            for column, value in ((1, 1), (2, 15), (3, 8)):
                bad = list(rows)
                bad[2] = (*rows[2][:column], value, *rows[2][column+1:])
                with self.assertRaises(ValueError):
                    tc_projections(bad, 65)

        for n, bound in ((16384, 8192), (22016, 16384), (22017, 22016)):
            wide = group(0, "ifn_tc_unpack", 5184, n) * 320 + group(1, "ifn_mx_expand", 10368, n) * 64
            if n <= 22016:
                self.assertEqual(tc_projections(wide, n, n)[0]["max_rows"], n)
            with self.assertRaisesRegex(ValueError, "Invalid expert gather"):
                tc_projections(wide, n, bound)

    def test_native_tiles_count_logical_rows_and_require_both_products(self):
        def row(name, x, y=1):
            return name, 0, 7, x, y, 100

        # 65 logical rows need 272 columns including 12 rows of padding.
        up = row("nvjet_sm120_oosss_mma_64x64x256_4_vec16_ue4m3_TNNN", 40, 9)
        down = row("nvjet_sm120_oosss_mma_128x32x256_4_vec16_ue4m3_TNNN", 72, 5)
        tile = [row("ifn_retile", 5184), row("ifn_pack", 87), up, row("ifn_native_activate", 585),
                row("ifn_retile", 2592), row("ifn_pack", 44), down, row("ifn_native_scatter", 65)]
        mx = row("nvjet_sm120_hss_mma_64x64x64_6", 16, 9)
        rows = tile * 320 + [row("ifn_tc_gather", 65), row("ifn_mx_expand", 10368),
                             mx, row("ifn_tc_swiglu", 585), row("ifn_mx_expand", 5184),
                             mx, row("ifn_tc_scatter", 65)] * 64
        timeline = []
        groups = tc_projections([(*r, i * 120) for i, r in enumerate(rows)], 65, native=True, timeline=timeline)
        self.assertEqual(len(timeline), len(rows))
        self.assertEqual(timeline[2][-1], "nvfp4x4_up")
        nv = groups[1]
        self.assertEqual((nv["tiles"], nv["picks"], nv["down_pack_ns"]), (320, 320 * 65, 32000))
        with self.assertRaises(ValueError):
            tc_projections(rows, 65)
        for bad in (tile[:-1], rows[8:], [*tile[:5], row("ifn_pack", 43), *rows[6:]],
                    [*tile[:6], mx, *rows[7:]], [*tile[:7], row("ifn_native_scatter", 66), *rows[8:]]):
            with self.assertRaises(ValueError):
                tc_projections(bad, 65, native=True)

    def test_native_plan_crossover_uses_logical_rows(self):
        def row(name, x, y=1):
            return name, 0, 7, x, y, 100

        for count in (128, 129):
            up = row("nvjet_sm120_oosss_mma_64x64x256_4_vec16_ue4m3_TNNN", 64, 9)
            down = row("nvjet_sm120_oosss_mma_128x32x256_4_vec16_ue4m3_TNNN", 128, 5)
            wide = row("nvjet_sm120_oosss_mma_256x128x128_3_vec16_ue4m3_TNNN", 40, 3)
            tile = [row("ifn_retile", 5184), row("ifn_pack", 144 if count == 128 else 159),
                    up if count == 128 else wide, row("ifn_native_activate", 9 * count),
                    row("ifn_retile", 2592), row("ifn_pack", 72 if count == 128 else 80),
                    down if count == 128 else wide, row("ifn_native_scatter", count)]
            self.assertEqual(native_projection(tile, 5504, True), count)
            if count == 129:
                with self.assertRaises(ValueError):
                    native_projection(tile, 5504, False)
            tile[2] = wide if count == 128 else up
            with self.assertRaises(ValueError):
                native_projection(tile, 5504, True)

    def test_partial_attention_tile(self):
        rows = []
        for layer in range(48):
            gpu = layer // 24
            rows.extend([("ifn_small_attention_state", gpu, 48, 32, 1, 100),
                         ("ifn_small_clip_queries", gpu, 8, 1, 1, 5),
                         ("ifn_small_score_tile", gpu, 2, 48, 1, 10),
                         ("ifn_small_attention_state", gpu, 48, 8, 1, 50)])
        times = attention(rows, 40)
        self.assertEqual(times["global_state"], 8*150/1e9)
        self.assertEqual(times["local_score_tile"], 40*10/1e9)
        with self.assertRaises(ValueError):
            attention(rows[:-1], 40)
        with self.assertRaises(ValueError):
            attention(rows, 41)

    def test_up_and_down_need_matching_grids(self):
        rows = []
        for gpu, fmt, layers, channels in [(0, 1, 24, 4), (1, 1, 16, 4), (1, 0, 8, 1)]:
            symbol = f"ifn_small_exact_expert_linear<(bool){fmt}, (bool)1, (bool)1, (int)4, (int){channels}>"
            grid = (symbol, gpu, 14, 2304//channels, 2*layers)
            rows.extend([(*grid, 10), ("ifn_small_expert_activation()", gpu, 14, 18, layers*8, 1),
                         (*grid, 5)])
        result = projections(rows, 1)
        self.assertEqual(result["seconds"]["nvfp4_up"], 20/1e9)
        self.assertEqual(result["seconds"]["mxfp8_down"], 5/1e9)
        for bad in [rows[:-1], rows[3:], rows[:2] + [rows[-1]] + rows[3:]]:
            with self.assertRaises(ValueError):
                projections(bad, 1)


    def test_shared_projection_and_tail(self):
        rows = []
        for gpu, fmt, layers in [(0, 1, 24), (1, 1, 16), (1, 0, 8)]:
            symbol = f"ifn_small_exact_expert_linear<(bool){fmt}, (bool)1, (bool)1, (int)4, (int)1>"
            up = [(symbol, gpu, 14, 2304, 2*layers - 4*fmt, 10)]
            if fmt:
                up.insert(0, ("ifn_shared_projection<(int)1>", gpu, 14, 1152, 1, 20))
            rows.extend(up + [("ifn_small_expert_activation()", gpu, 14, 18, layers*8, 1)] + up)
        result = projections(rows, 1)
        self.assertEqual(result["seconds"]["nvfp4_down"], 60/1e9)
        self.assertEqual(result["tiles"]["nvfp4"], 74)
        for bad in [rows[1:], [(*rows[0][:3], 576, 1, 20)] + rows[1:], rows[1:2] + rows[:1] + rows[2:]]:
            with self.assertRaises(ValueError):
                projections(bad, 1)


class Campaign(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pipeline.json"
        self.run_data = dict(tokens=[[1, 2, 3], [4, 5]], logits_sha256=["a", "b"],
                             wall=dict(seconds=5, tokens=5, ttft=[1, 2],
                                       experts=dict(misses=0, hits=6*384, upload_bytes=0)),
                             prefill=dict(seconds=2, tokens=3), decode=dict(seconds=3, tokens=3),
                             intervals=[[2, 2], [3]])

    def test_mixed_turnover_counts_queued_latency_and_excludes_cold_cohort(self):
        prompts = [[i] * 128 for i in range(24)]
        control = [dict(tokens=[i, i + 1], logits_sha256=f"{i:064x}") for i in range(24)]
        common = dict(prompts=prompts, profile="fp32", layer_cut=24, prefill_width=128, generate=128)
        self.path.write_text(json.dumps(dict(common, prompt_ids=prompts[0], alternate_prompt_ids=prompts[1],
                                             prompt_turnover=True, runs=control)))
        runs = []
        for i in range(0, 24, 4):
            group = control[i:i+4]
            wall = dict(tokens=8, seconds=100 if not i else 5, overlap_lower_seconds=1,
                        queue_s=[0, 0, 2, 2], ttft=[1, 1, 3, 3], experts=dict(upload_bytes=2**30))
            runs.append(dict(tokens=[c["tokens"] for c in group], intervals=[[1]]*4, wall=wall,
                             logits_sha256=[c["logits_sha256"] for c in group]))
        for arm in ("before", "after", "bounded"):
            dest = self.path.parent / arm / "pipeline.json"
            dest.parent.mkdir()
            report = dict(common, mode="mixed", turnover_width=4, runs=runs,
                          mixed_workers=2 if arm == "bounded" else 4)
            dest.write_text(json.dumps(report))
        result = compare_mixed(self.path.parent, self.path)["bounded"]
        self.assertEqual(result["wall_tps"], 1.6)
        self.assertEqual(result["second_s"], [3, 2, 4])
        self.assertEqual(result["upload_gib"], 5)
        dest.write_text(json.dumps(dict(report, mixed_workers=4)))
        with self.assertRaisesRegex(ValueError, "panel"):
            compare_mixed(self.path.parent, self.path)

    def read(self, **extra):
        data = dict(mode="overlap", prompts=[[1, 2], [3]], runs=[self.run_data, self.run_data])
        self.path.write_text(json.dumps({**data, **extra}))
        return summarize(self.path)

    def test_turnover_reversal_checks_each_prompt_and_excludes_first(self):
        paths = [self.path.with_name(f"arm{i}.json") for i in range(3)]
        ram = dict(process_storage_read_bytes=0)
        size = 17915904
        tiers = [dict(hits=384, misses=0, expert_upload_bytes=size)]
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], tc_picks=[190, 194],
                   expert_tiers=tiers, prefill_expert_tiers=tiers, prefill_ram=ram, decode_ram=ram,
                   prompt_swap_bytes=[0, 0], prefetch=dict(uploads=1, upload_bytes=size, unused=0, unused_bytes=0))
        data = dict(prompts=[[1], [2], [3]], prompt_turnover=True, cache=dict(no_peer_access=True),
                    runs=[dict(run, prefill_seconds=t) for t in (100, 1, 3)],
                    prompt_prefetch="previous-window-yield-v1")
        for path in paths:
            path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "last/first/last"):
            compare_prefetch_turnover(paths)
        data["prefetch_seed"] = "previous-first-window-v1"
        paths[1].write_text(json.dumps(data))
        trial = compare_prefetch_turnover(paths)[1]
        self.assertEqual(trial["fresh_tps"], 0.5)
        self.assertEqual(trial["fresh_upload_bytes"], 2 * size)
        for change in (dict(prompts=[[1], [3], [2]]), dict(cache=dict(no_peer_access=False))):
            paths[1].write_text(json.dumps(dict(data, **change)))
            with self.assertRaises(ValueError):
                compare_prefetch_turnover(paths)
        for change in (dict(tokens=[8]), dict(logits_sha256="cd"*32), dict(tc_picks=[191, 193]),
                       dict(tc_picks=[190, 193]), dict(prompt_swap_bytes=[0, 1])):
            data["runs"][2] = dict(run, prefill_seconds=3, **change)
            paths[1].write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                compare_prefetch_turnover(paths)

    def test_solo_rounds_preserve_entire_panel_and_exclude_first_pass(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], tc_picks=[190, 194],
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=0)],
                   prompt_swap_bytes=[0, 0], prefill_ram=ram, decode_ram=ram)
        runs = [dict(run, prefill_seconds=t) for t in (100, 50, 1, 1)]
        data = dict(prompts=[[1], [2]], runs=runs, generate=1, prompt_rounds=2)
        self.path.write_text(json.dumps(data))
        self.assertEqual(summarize(self.path)["repeat"]["prefill"], [1, 1, 1])
        for change in (dict(runs=runs[:-1]), dict(prompts=[[1], [1]]), dict(prompt_rounds=True),
                       dict(runs=runs[:-1] + [dict(runs[-1], tc_picks=[191, 193])])):
            self.path.write_text(json.dumps(dict(data, **change)))
            with self.assertRaises(ValueError):
                summarize(self.path)

    def test_rotation_pools_elapsed_time_and_distinguishes_fresh_from_revisits(self):
        def row(n, seconds):
            return dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], tc_picks=[192*n]*2,
                        expert_tiers=[dict(hits=384*n, misses=0, expert_upload_bytes=0)],
                        prompt_swap_bytes=[0, 0], prefill_seconds=seconds,
                        prefill_ram=dict(process_storage_read_bytes=n), decode_ram=dict(process_storage_read_bytes=0))
        data = dict(prompts=[[1], [2, 3], [4]], generate=1, prompt_rounds=3,
                    runs=[row(n, t) for n, t in zip([1, 2, 1]*3, [100, 8, 1, 1, 2, 3, 5, 6, 7])])
        self.path.write_text(json.dumps(data))
        phases = summarize(self.path)["rotation"]
        self.assertEqual(phases["first"]["seconds"], 100)
        self.assertEqual(phases["fresh"]["pooled_tps"], 3/9)
        self.assertEqual(phases["revisits"], dict(requests=6, tokens=8, seconds=24, pooled_tps=8/24,
                                                   ttft_s=[4, 1, 7], upload_bytes=0, storage_bytes=8))

    def test_pinning_charges_first_and_fresh_separately(self):
        from benchmark_small_campaign import compare_decode_pins, compare_solo_cache

        control = self.path.with_name("pins.json")
        ram = dict(process_storage_read_bytes=0)
        tiers = [dict(hits=767, misses=1, expert_upload_bytes=10, pinned_upload_bytes=4)]
        run = dict(tokens=[7, 8], logits_sha256="ab"*32, decode_seconds=[.5], prefill_seconds=2,
                   expert_tiers=[dict(tiers[0], expert_upload_bytes=20)],
                   prefill_expert_tiers=[dict(tiers[0], pinned_upload_bytes=0)], decode_expert_tiers=tiers,
                   prefill_ram=ram, decode_ram=ram)
        data = dict(prompts=[[1], [2]], runs=[dict(run, prefill_seconds=10), run], prompt_turnover=True,
                    generate=2, expert_pinned_mib=1, cache={})
        control.write_text(json.dumps(data))
        trial = dict(data, cache=dict(pin_decode=True))
        self.path.write_text(json.dumps(trial))
        _, report = compare_decode_pins(control, self.path)
        self.assertEqual(report["first"]["wall_s"], 10.5)
        self.assertEqual(report["fresh"]["wall_s"], 2.5)
        self.assertEqual(report["fresh"]["decode"]["pinned_upload_bytes"], 4)
        for override in (dict(cache={}), dict(expert_pinned_mib=2),
                         dict(runs=[run, dict(run, logits_sha256="cd"*32)]),
                         dict(runs=[run, dict(run, decode_expert_tiers=[dict(tiers[0], pinned_upload_bytes=11)])])):
            self.path.write_text(json.dumps(dict(trial, **override)))
            with self.assertRaises(ValueError):
                compare_decode_pins(control, self.path)

        admission = dict(frequency_cache=True, frequency_rows=64, frequency_mru=True, frequency_reset=True)
        self.path.write_text(json.dumps(dict(data, cache=admission)))
        original, candidate = compare_solo_cache(control, self.path, reset=True)
        self.assertEqual(original, candidate)
        for override in (dict(frequency_reset=False), dict(frequency_rows=128),
                         dict(frequency_mru=False), dict(pin_decode=True)):
            self.path.write_text(json.dumps(dict(data, cache=dict(admission, **override))))
            with self.assertRaises(ValueError):
                compare_solo_cache(control, self.path, reset=True)

    def test_solo_turnover_requires_distinct_inputs_and_never_reports_repeats(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7, 8], logits_sha256="ab"*32, decode_seconds=[0.1], prefill_seconds=2,
                   expert_tiers=[dict(hits=2*384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)
        data = dict(prompts=[[1], [2]], runs=[run, run], prompt_turnover=True)
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            summarize(self.path)
        result = summarize(self.path, solo_turnover=True)
        self.assertEqual(len(result["runs"]), 2)
        self.assertIsNone(result["repeat"])
        for invalid in (dict(prompts=[[1], [1]]), dict(runs=[run]), dict(mode="overlap"),
                        dict(prompt_turnover=False), dict(prompts=[[], [1]])):
            self.path.write_text(json.dumps(dict(data, **invalid)))
            with self.assertRaisesRegex(ValueError, "unique solo"):
                summarize(self.path, solo_turnover=True)

    def test_crossover_requires_sustained_lead(self):
        rows = [dict(prefill_seconds=4, decode_seconds=[2, 1, 4]),
                dict(prefill_seconds=6, decode_seconds=[2, 3, 2])]
        curve = completion_curve(rows)
        self.assertEqual(curve, [5, 7, 9, 12])
        self.assertEqual(stable_lead(curve, [4, 8, 9, 13]), 4)
        self.assertEqual(stable_lead(curve, [6, 8, 10, 13]), 1)
        self.assertIsNone(stable_lead(curve, [6, 8, 10, 12]))
        with self.assertRaises(ValueError):
            stable_lead(curve, [6])

    def test_crossover_uses_all_fresh_intervals(self):
        ram = dict(process_storage_read_bytes=0)
        plan = "lt-e2m1x4-128-1024col-cut128-nosplit-v1"

        def tiers(n):
            return [dict(gpu=i, hits=192*n, misses=0, staged_upload_bytes=0,
                         expert_upload_bytes=0, pinned_upload_bytes=0) for i in range(2)]

        def panel(wide):
            rows = 22016 if wide else 8192
            run = dict(tokens=list(range(512)), tc_picks=[192, 192],
                       prefill_seconds=2 if wide else 4, prompt_body_seconds=1,
                       decode_seconds=[0.03125 if wide else 0.015625]*511,
                       prefill_logits_sha256="ab"*32, logits_sha256="cd"*32,
                       prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                       prefill_ram=ram, decode_ram=ram, prefetch=dict(upload_bytes=0, uploads=0),
                       expert_tiers=tiers(512), prefill_expert_tiers=tiers(1), decode_expert_tiers=tiers(511),
                       solo_remote=98112, solo_parallel=0)
            return dict(runs=[dict(run, prefill_seconds=50)]+[run]*6, generate=512, layer_cut=24,
                        prompts=[[i] for i in range(7)], prompt_turnover=True, frame_mode="device_rows",
                        prompt_prefetch="previous-window-yield-v1", continuation="scalar-stripe-v1",
                        decode_eviction="stripe-prompt-sqrt-lfu7-match32-v1", scan_keep_rows=256 if wide else 32,
                        decode_stage=dict(cpus=list(range(14)), pinned_mib=12, chunk_mib=1),
                        expert_window_rows=rows, expert_gemm=dict(profile=plan, tile_rows=rows//4))

        control = self.path.with_suffix(".control")
        control.write_text(json.dumps(panel(False)))
        trial = panel(True)
        self.path.write_text(json.dumps(trial))
        with self.assertRaisesRegex(ValueError, "distinct crossover"):
            compare_solo_crossover([control, self.path, control])
        back = self.path.with_suffix(".return")
        back.write_text(control.read_text())
        paths = [control, self.path, back]
        result = compare_solo_crossover(paths)
        self.assertEqual(result["small_leads_from_output"][0]["mean"], 130)
        self.assertEqual(result["panels"][1]["fresh"]["decode_quarters_tps"], [32]*4)
        trial["runs"][0]["logits_sha256"] = "ee"*32
        self.path.write_text(json.dumps(trial))
        with self.assertRaisesRegex(ValueError, "divergent"):
            compare_solo_crossover(paths)

        matched = panel(False)
        for row in matched["runs"][1:]:
            row["prefill_seconds"] = 5
            row["decode_seconds"] = [0.0078125] * 511
        self.path.write_text(json.dumps(matched))
        with self.assertRaisesRegex(ValueError, "Mismatched crossover"):
            compare_solo_crossover(paths)
        measured = compare_solo_crossover(paths, matched=True)
        self.assertEqual(measured["mean"], dict(center=130, outer=None))
        self.assertEqual(measured["per_request"], [measured["mean"]] * 6)
        self.assertEqual(compare_solo_crossover([self.path, control, back], matched=True)["mean"],
                         dict(center=None, outer=None))
        back.write_text(self.path.read_text())
        self.assertEqual(compare_solo_crossover([self.path, control, back], matched=True)["mean"],
                         dict(center=None, outer=130))
        back.write_text(control.read_text())
        matched["layer_cut"] = 25
        self.path.write_text(json.dumps(matched))
        with self.assertRaisesRegex(ValueError, "Unrelated crossover"):
            compare_solo_crossover(paths, matched=True)
        matched["layer_cut"] = 24
        matched["runs"][0]["solo_remote"] -= 1
        self.path.write_text(json.dumps(matched))
        with self.assertRaisesRegex(ValueError, "remote pick"):
            compare_solo_crossover(paths, matched=True)

    def test_single_request_stripes_count_one_history(self):
        ram = dict(process_storage_read_bytes=0)
        tiers = [dict(gpu=i, hits=191, misses=1, staged_upload_bytes=17915904,
                      expert_upload_bytes=17915904, pinned_upload_bytes=0) for i in range(2)]
        run = dict(tokens=[7, 8], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                   decode_seconds=[0.1], prefill_seconds=2, prompt_body_seconds=1.9,
                   prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                   expert_tiers=[dict(hits=3*384-2, misses=2, expert_upload_bytes=35831808)],
                   prefill_ram=ram, decode_ram=ram, decode_expert_tiers=tiers,
                   solo_remote=181, solo_parallel=1)
        data = dict(prompts=[[1, 2]], frame_mode="device_rows", generate=2, layer_cut=24,
                    decode_stage=dict(cpus=list(range(14)), pinned_mib=12, chunk_mib=1),
                    continuation="scalar-stripe-v1", decode_eviction="stripe-prompt-sqrt-lfu7-match32-v1",
                    runs=[run, run])

        def check(**changes):
            self.path.write_text(json.dumps(dict(data, **changes)))
            return summarize(self.path)["runs"][0]

        self.assertEqual(check()["decode"], 10)
        for changes in (dict(continuation="scalar-layer-owner-v1"), dict(decode_stage={}),
                        dict(decode_eviction="local-prompt-sqrt-lfu7-match32-v1"),
                        dict(runs=[dict(run, solo_remote=385)]), dict(runs=[dict(run, solo_parallel=2)]),
                        dict(runs=[dict(run, decode_expert_tiers=[tiers[0], dict(tiers[1], hits=-1, misses=193)])]),
                        dict(runs=[dict(run, decode_expert_tiers=tiers[:1])])):
            with self.assertRaisesRegex(ValueError, "stripe"):
                check(**changes)

        run["tc_picks"] = [384]
        data.update(runs=[run]*7, expert_pinned_mib=0)
        data["decode_stage"]["sha256"] = "ee"*32
        control = dict(data, continuation="scalar-layer-owner-v1",
                       decode_eviction="local-prompt-sqrt-lfu7-match32-v1",
                       decode_stage=dict(data["decode_stage"], cpus=list(range(7)), pinned_mib=6),
                       runs=[{k: v for k, v in run.items() if not k.startswith("solo_")}]*7)
        other = self.path.with_suffix(".control")
        other.write_text(json.dumps(control))
        check()
        self.assertIn("decode", compare_solo_stripe([other, self.path, other]))
        check(scan_keep_rows=32)
        with self.assertRaisesRegex(ValueError, "stripe controls"):
            compare_solo_stripe([other, self.path, other])

        # A fresh panel may vary across requests, never between matched arms.
        for report in (data, control):
            report.update(prompts=[[i, 1] for i in range(7)], prompt_turnover=True)
            report["runs"] = [dict(row, tokens=[i, 8], tc_picks=[384, 384],
                                   prefill_expert_tiers=tiers, decode_expert_tiers=tiers)
                              for i, row in enumerate(report["runs"])]
        other.write_text(json.dumps(control))
        self.path.write_text(json.dumps(data))
        panels = compare_solo_stripe([other, self.path, other])
        self.assertEqual(panels[1]["first"]["requests"], 1)
        self.assertEqual(panels[1]["fresh"]["useful"], 6)
        self.assertEqual(panels[1]["fresh"]["prefill_tps"], 1)
        plan = dict(profile="lt-e2m1x4-128-1024col-cut128-nosplit-v1", tile_rows=2048)
        other.write_text(json.dumps(dict(data, expert_window_rows=8192, expert_gemm=plan)))
        wide = dict(data, expert_window_rows=22016, expert_gemm=dict(plan, tile_rows=5504))
        self.path.write_text(json.dumps(wide))
        self.assertEqual(compare_solo_window([other, self.path])[1], panels[1])
        with self.assertRaisesRegex(ValueError, "bounded prompt"):
            compare_solo_window([other, self.path], prefetch=True)
        self.path.write_text(json.dumps(dict(wide, expert_gemm=plan)))
        with self.assertRaisesRegex(ValueError, "GEMM tile"):
            compare_solo_window([other, self.path])
        self.path.write_text(json.dumps(dict(wide, scan_keep_rows=32)))
        with self.assertRaisesRegex(ValueError, "rotation controls"):
            compare_solo_window([other, self.path])
        other.write_text(json.dumps(dict(wide, scan_keep_rows=32)))
        with self.assertRaisesRegex(ValueError, "retention change"):
            compare_solo_window([other, self.path], retention=True)
        self.path.write_text(json.dumps(dict(wide, scan_keep_rows=256)))
        self.assertEqual(compare_solo_window([other, self.path], retention=True)[1], panels[1])
        native = dict(wide, attention_tile=512, attention_profile="maya-flash-f16-f32kv-v1",
                      prefill_profile="native-nvfp4x4-f32-v1")
        other.write_text(json.dumps(dict(native, cache=dict(head_on_first=True))))
        split = dict(head_partition="vocabulary-100032-v1")
        self.path.write_text(json.dumps(dict(native, cache=split)))
        self.assertEqual(compare_solo_window([other, self.path], split_head=True)[1], panels[1])
        for bad in ({}, dict(split, head_on_first=True), dict(head_partition="unknown"),
                    dict(split, expert_ram_mib=1)):
            self.path.write_text(json.dumps(dict(native, cache=bad)))
            with self.assertRaises(ValueError):
                compare_solo_window([other, self.path], split_head=True)
        other.write_text(json.dumps(native))
        for flag, field, target in (("flash_group", "flash_group", 512), ("backing", "expert_pinned_mib", 61420)):
            trial = dict(native, **{field: target})
            if flag == "backing":
                self.path.write_text(json.dumps(trial))
                with self.assertRaisesRegex(ValueError, "pinned prompt traffic"):
                    compare_solo_window([other, self.path], backing=True)
                pinned = [dict(t, pinned_upload_bytes=t["expert_upload_bytes"], staged_upload_bytes=0)
                          for t in tiers]
                trial["runs"] = [dict(row, prefill_expert_tiers=pinned) for row in native["runs"]]
            self.path.write_text(json.dumps(trial))
            result = compare_solo_window([other, self.path], **{flag: True})[1]
            self.assertEqual(result["fresh"]["decode"], panels[1]["fresh"]["decode"])
            self.assertEqual(result["fresh"]["prefill_tps"], panels[1]["fresh"]["prefill_tps"])
            for bad in (dict(trial, **{field: target + 1}), dict(trial, attention_tile=128),
                        dict(trial, runs=[dict(row, solo_remote=180) for row in trial["runs"]])):
                self.path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    compare_solo_window([other, self.path], **{flag: True})
        other.write_text(json.dumps(dict(wide, scan_keep_rows=32)))
        recycled = dict(wide, scan_keep_rows=32, scan_recycle="reserve-only-v1")
        self.path.write_text(json.dumps(recycled))
        self.assertEqual(compare_solo_window([other, self.path], recycle=True)[1], panels[1])
        for flags in (dict(recycle=True, retention=True), dict(recycle=True, rank_tail=True)):
            with self.assertRaisesRegex(ValueError, "slot recycling"):
                compare_solo_window([other, self.path], **flags)
        changed = [dict(row, solo_remote=180) for row in recycled["runs"]]
        self.path.write_text(json.dumps(dict(recycled, runs=changed)))
        with self.assertRaisesRegex(ValueError, "remote selection"):
            compare_solo_window([other, self.path], recycle=True)
        # Preserve every other flag and reject unrecognized retention policies.
        base = dict(recycled, scan_rank_tail=512, expert_pinned_mib=0)
        other.write_text(json.dumps(base))
        self.path.write_text(json.dumps(dict(base, scan_format_bands="eight-by-format-v1")))
        compare_solo_window([other, self.path], format_bands=True)
        with self.assertRaises(ValueError):
            compare_solo_window([other, self.path], format_bands=True, recycle=True)
        self.path.write_text(json.dumps(dict(base, scan_format_bands="unknown")))
        with self.assertRaises(ValueError):
            compare_solo_window([other, self.path], format_bands=True)
        other.write_text(json.dumps(dict(wide, scan_keep_rows=32)))
        self.path.write_text(json.dumps(dict(recycled, scan_keep_rows=256)))
        with self.assertRaisesRegex(ValueError, "rotation controls"):
            compare_solo_window([other, self.path], recycle=True)
        self.path.write_text(json.dumps(dict(recycled, scan_recycle="unknown")))
        with self.assertRaisesRegex(ValueError, "slot recycling"):
            compare_solo_window([other, self.path], recycle=True)
        other.write_text(json.dumps(dict(wide, scan_keep_rows=1)))
        self.path.write_text(json.dumps(dict(wide, scan_keep_rows=1, scan_rank_tail=1)))
        self.assertEqual(compare_solo_window([other, self.path], rank_tail=True)[1], panels[1])
        self.path.write_text(json.dumps(dict(wide, scan_keep_rows=1, scan_rank_tail=2)))
        with self.assertRaisesRegex(ValueError, "shorter retention"):
            compare_solo_window([other, self.path], rank_tail=True)
        other.write_text(json.dumps(control))
        data["runs"][4]["prefill_logits_sha256"] = "df"*32
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "divergent"):
            compare_solo_stripe([other, self.path, other])

    def test_continuation_counts_only_scalar_steps_and_checks_boundary(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7, 8, 9], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                   decode_seconds=[0.1, 0.4], prefill_seconds=2, prompt_body_seconds=1.9,
                   prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                   expert_tiers=[dict(hits=4*384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)

        def sample(**changes):
            data = dict(prompts=[[1, 2]], frame_mode="device_rows", generate=3,
                        continuation="scalar-layer-owner-v1", runs=[run, dict(run, **changes)])
            self.path.write_text(json.dumps(data))
            return summarize(self.path)["runs"][1]

        result = sample()
        self.assertEqual((result["ttft"], result["useful"], result["decode"]), ([2], 2, 4))
        for change in (dict(prefill_logits_sha256="ac"*32), dict(prefill_logits_sha256=None),
                       dict(prompt_body_seconds=2.1), dict(decode_swap_bytes=[0, 4096]),
                       dict(prompt_swap_bytes=[4096, 0]), dict(tokens=[7, 8])):
            with self.assertRaises(ValueError):
                sample(**change)

        sample()
        data = json.loads(self.path.read_text())
        data.update(decode_peer="mixed-remote-hits-v1", layer_cut=24)
        data["runs"][0]["peer_cumulative"] = [[2, 4], [3, 5]]
        for counters in ([[3, 11], [3, 5]], [[3, 12], [3, 5]], [[1, 4], [3, 5]], [[2, 4]]):
            data["runs"][1]["peer_cumulative"] = counters
            self.path.write_text(json.dumps(data))
            if counters == [[3, 11], [3, 5]]:
                summarize(self.path)
            else:
                with self.assertRaisesRegex(ValueError, "peer"):
                    summarize(self.path)

    def test_decode_clip_requires_matched_controls_and_full_predictions(self):
        ram = dict(process_storage_read_bytes=0)
        row = dict(tokens=[7, 8], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                   decode_seconds=[0.1], prefill_seconds=2, prompt_body_seconds=1.9,
                   tc_picks=[384, 384], prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                   expert_tiers=[dict(hits=3*384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)
        control = dict(prompts=[[1, 2]], frame_mode="device_rows", generate=2,
                       continuation="scalar-layer-owner-v1", runs=[row]*7,
                       decode_attention="contiguous-query-tile-v2")
        candidate = dict(control, decode_attention="contiguous-query-tile-v3")
        self.path.write_text(json.dumps(control))
        other = self.path.with_name("candidate.json")

        def compare(**changes):
            other.write_text(json.dumps(dict(candidate, **changes)))
            return compare_decode_clip([self.path, other, self.path])

        for change in (dict(prompts=[[2, 1]]), dict(runs=[row]*6), dict(generate=3),
                       dict(runs=[dict(row, logits_sha256="ef"*32)]*7),
                       dict(runs=[dict(row, tc_picks=[0, 0])]*7)):
            with self.assertRaises(ValueError):
                compare(**change)
        for arm in compare()["decode"]["comparisons"]:
            self.assertEqual(arm["paired_bootstrap_95"], [1, 1])

    def test_stage_reversal_requires_exact_traffic_and_pins(self):
        ram = dict(process_storage_read_bytes=0)
        tiers = [dict(gpu=i, hits=575, misses=1, expert_upload_bytes=10,
                      pinned_upload_bytes=4, staged_upload_bytes=0) for i in range(2)]
        row = dict(tokens=[7, 8], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                   decode_seconds=[0.1], prefill_seconds=2, prompt_body_seconds=1.9,
                   tc_picks=[384, 384], prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0],
                   expert_tiers=tiers, prefill_expert_tiers=tiers, decode_expert_tiers=tiers,
                   prefill_ram=ram, decode_ram=ram)
        control = dict(prompts=[[1, 2]], frame_mode="device_rows", generate=2, expert_pinned_mib=61424,
                       continuation="scalar-layer-owner-v1", runs=[row]*7)
        self.path.write_text(json.dumps(control))
        other = self.path.with_name("candidate.json")
        stage = dict(cpus=list(range(7)), chunk_mib=1, pinned_mib=6, sha256="ad"*32)
        staged = [dict(t, staged_upload_bytes=6) for t in tiers]

        def compare(**changes):
            test = dict(row, decode_expert_tiers=staged)
            test.update(changes)
            other.write_text(json.dumps(dict(control, decode_stage=stage, runs=[test]*7)))
            return compare_decode_stage([self.path, other, self.path])

        self.assertIn("decode", compare())
        for change in (dict(decode_expert_tiers=tiers), dict(prefill_expert_tiers=staged),
                       dict(decode_expert_tiers=[dict(t, hits=573) for t in staged]),
                       dict(tokens=[7, 9])):
            with self.assertRaises(ValueError):
                compare(**change)
        stage["pinned_mib"] = 7
        with self.assertRaises(ValueError):
            compare()

    def test_peer_comparison_requires_two_directions_and_exact_outputs(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7, 8], logits_sha256="ab"*32, prefill_logits_sha256="cd"*32,
                   decode_seconds=[0.1], prefill_seconds=2, prompt_body_seconds=1.9,
                   prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0], tc_picks=[384, 384],
                   expert_tiers=[dict(hits=3*384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)
        data = dict(prompts=[[1, 2]], frame_mode="device_rows", generate=2, layer_cut=24,
                    continuation="scalar-layer-owner-v1", decode_eviction="remote-layers-first-v1")
        self.path.write_text(json.dumps(dict(data, runs=[run, run])))
        peer = self.path.with_name("peer.json")

        def check(**changes):
            rows = dict(run, peer_cumulative=[[1, 1], [1, 1]])
            rows.update(changes)
            peer.write_text(json.dumps(dict(data, decode_peer="mixed-remote-hits-v1", runs=[rows, rows])))
            return compare_peer(self.path, peer)

        self.assertEqual(check()["peer_counts"], [[1, 1], [1, 1]])
        for change in (dict(peer_cumulative=[[1, 1], [0, 0]]), dict(tokens=[7, 9]),
                       dict(tc_picks=[385, 383]), dict(logits_sha256="ef"*32)):
            with self.assertRaises(ValueError):
                check(**change)

    def check_matched_mtp(self, native, striped, separate, stage):
        baseline = json.loads(native.read_text())
        ref = dict(baseline, layer_cut=24, continuation="scalar-layer-owner-v1",
                   decode_eviction="remote-layers-first-v1", prompt_turnover=False)
        native.write_text(json.dumps(ref))
        trial = json.loads(striped.read_text())
        for r in trial["runs"]:
            r.update(prefill=1)
        striped.write_text(json.dumps(trial))
        tiers = [dict(gpu=i, hits=127*192-1, misses=1, staged_upload_bytes=100,
                      expert_upload_bytes=100, pinned_upload_bytes=0) for i in range(2)]
        runs = [dict(r, prefill_seconds=2, prompt_body_seconds=1, solo_remote=127*192, solo_parallel=1,
                     prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0], decode_expert_tiers=tiers,
                     expert_tiers=[dict(hits=255*384-2, misses=2, expert_upload_bytes=200)],
                     prefill_ram=dict(process_storage_read_bytes=0), decode_ram=dict(process_storage_read_bytes=0))
                for r in ref["runs"]]
        scalar = dict(ref, continuation="scalar-stripe-v1", decode_eviction="stripe-lru-v1",
                      scan_keep_rows=4, decode_stage=stage, runs=runs)
        before, after = [self.path.with_name(name) for name in ("before.json", "after.json")]
        before.write_text(json.dumps(scalar))

        def compare(**changes):
            after.write_text(json.dumps(dict(scalar, **changes)))
            report = compare_mtp(native, striped, separate=separate, matched=[before, after])
            self.assertEqual(report["prefill"]["prefill_profile"], "native-nvfp4x4-f32-v1")
            self.assertEqual(report["decode"]["verifier"], "temporal-stripe-keep4-v1")
            return report["runs"][0]

        row = compare()
        self.assertEqual(row["before_scalar_tps"], 1)
        self.assertEqual(row["before_hit_scalar_ms"], 126000)
        self.assertEqual(row["after_tail_scalar_ms"], 1000)
        self.assertEqual(row["after_miss_scalar_ms"], 0)
        self.assertAlmostEqual(row["before_target_budget_ms"], 127000 / 64 - row["non_target_ms_per_step"])
        self.assertAlmostEqual(row["after_tail_delta_ms"], 21 - 1000)
        # Disposition deltas plus time outside the blocks must close to wall time.
        for label in ("before", "after"):
            delta = sum(row[f"{label}_{k}_delta_ms"] for k in ("hit", "miss", "tail"))
            self.assertAlmostEqual(delta + row["other_ms"], (2 - 127) * 1000)
        self.assertEqual(row["after_decode_speedup"], 127 / 2)
        self.assertEqual(row["before_wall_speedup"], 129 / 3)
        for override in (dict(scan_keep_rows=32), dict(decode_stage=dict(stage, cpus=list(range(1, 15)))),
                         dict(decode_eviction="stripe-prompt-sqrt-lfu7-match32-v1")):
            with self.assertRaisesRegex(ValueError, "scalar placement"):
                compare(**override)
        with self.assertRaisesRegex(ValueError, "scalar evidence"):
            compare(runs=[dict(r, tc_picks=[0, 1]) for r in runs])
        with self.assertRaisesRegex(ValueError, "distinct staged"):
            compare_mtp(native, striped, separate=separate, matched=[before, before])
        policy = "stripe-prompt-sqrt-lfu7-match32-v1"
        striped.write_text(json.dumps(dict(trial, target_eviction=policy)))
        with self.assertRaisesRegex(ValueError, "scalar placement"):
            compare()
        scalar["decode_eviction"] = policy
        before.write_text(json.dumps(scalar))
        self.assertEqual(compare()["after_scalar_tps"], 1)
        striped.write_text(json.dumps(dict(trial, target_eviction="unknown")))
        with self.assertRaisesRegex(ValueError, "eviction policy"):
            compare()
        striped.write_text(json.dumps(trial))
        native.write_text(json.dumps(baseline))

    def test_extended_verification_crosses_old_limit_and_counts_tail(self):
        prompts = [[x]*128 for x in range(2)]
        sig = dict(tokens=list(range(128)), logits_sha256="ab"*32)
        control = self.path.with_name("greedy.json")
        control.write_text(json.dumps(dict(revision="pin", prompts=prompts, generate=128, prefill_width=128,
                                           runs=[dict(**sig, decode_seconds=[1]*127)]*14)))
        blocks = [dict(rows=2, proposals=[i], accepted=1, correction=None, discarded=0, seconds=.01)
                  for i in range(1, 127, 2)]
        blocks.append(dict(rows=1, proposals=[], accepted=0, correction=None, discarded=0, seconds=.01))
        runs = [dict(**sig, case=i, prompt=prompts[i%2], mode="verify", draft_prefix=True,
                     blocks=blocks, decode=2) for i in range(14)]
        trial = dict(target="pin", independent_greedy=True, target_width=2, prefill_width=128, runs=runs)
        self.path.write_text(json.dumps(trial))
        row = compare_mtp(control, self.path)["runs"][0]
        self.assertEqual((row["useful"], row["steps"], row["accepted"]), (127, 64, 63))
        for bad in (dict(trial, prefill_width=64), dict(trial, runs=runs[:-1])):
            self.path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                compare_mtp(control, self.path)
        profile = dict(prefill_profile="native-nvfp4x4-f32-v1", frame_mode="device_rows",
                       continuation="scalar-layer-owner-v1",
                       expert_gemm=dict(profile="lt-e2m1x4-128col-nosplit-v1"),
                       mx_gemm=dict(profile="lt-128col-nosplit-v1"),
                       dense_profile="bf16-rn-direct-f32-v1", attention_profile="maya-flash-f16-f32kv-v1")
        evidence = dict(prefill_logits_sha256="ba"*32, tc_picks=[24576, 24576])
        native = self.path.with_name("native.json")
        reference = json.loads(control.read_text())
        for row in reference["runs"]:
            row.update(evidence)
        native.write_text(json.dumps(dict(reference, **profile)))
        verification = dict(trial, native_target=profile, runs=[dict(row, **evidence) for row in runs])
        self.path.write_text(json.dumps(verification))
        compare_mtp(native, self.path)
        with self.assertRaises(ValueError):
            compare_mtp(control, self.path)
        for inputs in (896, 1920):
            wide = [[i]*inputs for i in range(2)]
            counts = [inputs * 24 * 8]*2
            native.write_text(json.dumps(dict(reference, **profile, prompts=wide, prefill_width=inputs + 128,
                                              runs=[dict(r, tc_picks=counts) for r in reference["runs"]])))
            candidate = dict(verification, prefill_width=inputs + 128, runs=[
                dict(r, prompt=wide[i%2], tc_picks=counts) for i, r in enumerate(verification["runs"])])
            self.path.write_text(json.dumps(candidate))
            self.assertEqual(compare_mtp(native, self.path)["runs"][0]["useful"], 127)
            for bad in (dict(candidate, prefill_width=128), dict(candidate, runs=verification["runs"])):
                self.path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    compare_mtp(native, self.path)
        striped = self.path.with_name("striped.json")
        separate = self.path.with_name("separate.json")
        native.write_text(json.dumps(dict(reference, **profile, cache=dict(no_peer_access=True))))
        rows = [dict(r, dense_rows=True) for r in verification["runs"]]
        base = dict(verification, no_peer_access=True, runs=rows, draft_pick="device-first-max-v1",
                    draft_history="committed-tiles8-v1")
        separate.write_text(json.dumps(base))

        def compare_striped(**changes):
            records = [dict(r, remote_picks=21000, parallel_refills=100) for r in rows]
            records[0].update(changes)
            striped.write_text(json.dumps(dict(base, target_experts="temporal-stripe-keep4-v1", runs=records)))
            return compare_mtp(native, striped, separate=separate)

        compare_striped()
        for change in (dict(remote_picks=0), dict(remote_picks=63*48*16), dict(parallel_refills=63*48+1)):
            with self.assertRaises(ValueError):
                compare_striped(**change)
        # Only the striped verifier owns the rings. Its independent
        # controls retain their original metadata and proposal sequence.
        compare_striped()
        staged = json.loads(striped.read_text())
        target_stage = dict(pinned_mib=12, chunk_mib=1, cpus=list(range(14)), sha256="ac"*32)
        native.write_text(json.dumps(dict(reference, **profile, expert_pinned_mib=0, cache=dict(no_peer_access=True))))
        for r in staged["runs"]:
            for block in r["blocks"]:
                block.update(upload_bytes=[3, 5], target_seconds=.01, commit_seconds=.001)
            r.update(decode_staged_bytes=[192, 320], decode_upload_bytes=[192, 320], decode_pinned_bytes=[0, 0])

        def check_stage(**changes):
            striped.write_text(json.dumps(dict(staged, **changes)))
            compare_mtp(native, striped, separate=separate)

        check_stage(target_stage=target_stage)
        self.check_matched_mtp(native, striped, separate, target_stage)
        with self.assertRaisesRegex(ValueError, "capture overhead"):
            check_stage(target_stage=target_stage, diagnostic="mtp-routes-v1")
        with self.assertRaisesRegex(ValueError, "Missing verifier staging"):
            check_stage()
        for bad in (None, dict(target_stage, cpus=[1]*14), dict(target_stage, pinned_mib=6),
                    dict(target_stage, sha256="bad"), dict(target_stage, chunk_mib=2)):
            with self.assertRaisesRegex(ValueError, "Invalid verifier staging"):
                check_stage(target_stage=bad)
        for bad in (dict(decode_staged_bytes=[192, 319]), dict(decode_pinned_bytes=[0, 1]),
                    dict(decode_staged_bytes=[192, 320.0])):
            with self.assertRaisesRegex(ValueError, "staging traffic"):
                check_stage(target_stage=target_stage, runs=[dict(staged["runs"][0], **bad), *staged["runs"][1:]])
        native.write_text(json.dumps(dict(reference, **profile, cache=dict(no_peer_access=True))))
        with self.assertRaisesRegex(ValueError, "Invalid verifier staging"):
            check_stage(target_stage=target_stage)
        stale = [dict(rows[0], prefill_logits_sha256="ff"*32), *rows[1:]]
        separate.write_text(json.dumps(dict(base, runs=stale)))
        with self.assertRaisesRegex(ValueError, "control prefill mismatch"):
            compare_striped()
        native.write_text(json.dumps(dict(reference, **profile)))
        for override in (dict(tc_picks=[24575, 24577]), dict(prefill_logits_sha256="bb"*32)):
            verification["runs"][0].update(evidence | override)
            self.path.write_text(json.dumps(verification))
            with self.assertRaises(ValueError):
                compare_mtp(native, self.path)
        blocks[-1].update(rows=2, proposals=[3], correction=127, discarded=1)
        self.path.write_text(json.dumps(trial))
        with self.assertRaises(ValueError):
            compare_mtp(control, self.path)

    def test_speculative_accounting(self):
        prompts = [[x]*64 for x in range(2)]
        sig = dict(tokens=[7, 8, 9, 10], logits_sha256="ab"*32)
        control = self.path.with_name("greedy.json")
        control.write_text(json.dumps(dict(revision="pin", prompts=prompts, generate=64,
                                           runs=[dict(**sig, decode_seconds=[1]*3)]*14)))
        blocks = [dict(rows=2, proposals=[4], accepted=0, correction=8, discarded=1, seconds=.25),
                  dict(rows=2, proposals=[9], accepted=1, correction=None, discarded=0, seconds=.125)]
        runs = [dict(**sig, case=i, prompt=prompts[i%2], mode="verify", draft_prefix=True, dense_rows=True,
                     blocks=blocks, decode=2) for i in range(14)]

        def compare(**changes):
            rows = runs[:-1] + [dict(runs[-1], **changes)]
            self.path.write_text(json.dumps(dict(target="pin", independent_greedy=True,
                                                 target_width=2, runs=rows)))
            return compare_mtp(control, self.path)

        warm = compare()["warm"][1]
        data = json.loads(self.path.read_text())
        cached = self.path.with_name("cached.json")
        candidate = dict(data, draft_history="committed-tiles8-v1")
        cached.write_text(json.dumps(candidate))
        compare_mtp(control, cached, uncached=self.path)
        picked = self.path.with_name("picked.json")
        fast = dict(candidate, draft_pick="device-first-max-v1")
        picked.write_text(json.dumps(fast))
        compare_mtp(control, picked, captured=cached)
        joint = self.path.with_name("grouped.json")
        joint.write_text(json.dumps(dict(fast, target_experts="temporal-pair-v1")))
        compare_mtp(control, joint, separate=picked)
        with self.assertRaisesRegex(ValueError, "dense rows"):
            changed = [dict(fast["runs"][0], dense_rows=False), *fast["runs"][1:]]
            joint.write_text(json.dumps(dict(fast, target_experts="temporal-pair-v1", runs=changed)))
            compare_mtp(control, joint, separate=picked)
        with self.assertRaisesRegex(ValueError, "separate-row"):
            compare_mtp(control, joint)
        with self.assertRaisesRegex(ValueError, "cache profiles"):
            compare_mtp(control, joint, separate=cached)
        with self.assertRaisesRegex(ValueError, "cache profiles"):
            compare_mtp(control, picked, captured=self.path)
        with self.assertRaisesRegex(ValueError, "one draft change"):
            compare_mtp(control, picked, captured=cached, uncached=self.path)
        picked.write_text(json.dumps(dict(fast, draft_pick="unknown")))
        with self.assertRaisesRegex(ValueError, "token profile"):
            compare_mtp(control, picked, captured=cached)
        # A different rejected token leaves the target stream unchanged.
        candidate["runs"][0]["blocks"][0]["proposals"] = [5]
        picked.write_text(json.dumps(fast))
        with self.assertRaisesRegex(ValueError, "changed proposal"):
            compare_mtp(control, picked, captured=cached)
        cached.write_text(json.dumps(candidate))
        with self.assertRaisesRegex(ValueError, "changed proposal"):
            compare_mtp(control, cached, uncached=self.path)
        self.path.write_text(json.dumps(dict(data, no_peer_access=True)))
        with self.assertRaisesRegex(ValueError, "matched"):
            compare_mtp(control, self.path)
        self.assertEqual(warm["draft_ms"][0], 375)
        self.assertEqual(warm["per_step"][0], 1.5)
        self.assertEqual(warm["mtp"][0], 1.5)
        self.assertEqual(warm["accepted"][0], 1)
        for override in [dict(logits_sha256="cd"*32), dict(prompt=prompts[0]),
                         dict(blocks=blocks[:1]), dict(blocks=blocks*2),
                         dict(blocks=[dict(blocks[0], discarded=0), blocks[1]])]:
            with self.assertRaises(ValueError):
                compare(**override)

    def test_verifier_matches_only_committed_greedy_positions(self):
        from benchmark_small_campaign import verification_costs

        blocks = [
            dict(rows=2, discarded=1, accepted=0, proposals=[4], upload_bytes=[2**20, 0]),
            dict(rows=2, discarded=0, accepted=1, proposals=[9], upload_bytes=[0, 2**21]),
            dict(rows=1, discarded=0, accepted=0, proposals=[], upload_bytes=[0, 0])]
        for block in blocks:
            block.update(seconds=.125, target_seconds=.25, commit_seconds=.125)
        greedy = dict(decode_seconds=[.125, .25, .5, 1.])
        trial = dict(decode=2., blocks=blocks, decode_upload_bytes=[2**20, 2**21])
        costs = verification_costs(greedy, trial)
        self.assertEqual([costs[k + "_greedy_ms"] for k in ("miss", "hit", "tail")], [125, 750, 1000])
        self.assertEqual((costs["target_ms"], costs["commit_ms"], costs["other_ms"]), (750, 375, 500))
        self.assertEqual((costs["hit_upload_mib"], costs["miss_upload_mib"]), (2, 1))
        self.assertEqual(costs["miss_mtp_ms"], 500)
        self.assertEqual(costs["greedy_budget_ms_per_step"], 625)
        self.assertEqual(costs["target_ms_per_step"], 250)
        self.assertAlmostEqual(costs["non_target_ms_per_step"], 1250 / 3)
        with self.assertRaisesRegex(ValueError, "Incomplete committed"):
            verification_costs(dict(decode_seconds=[.125]*5), trial)
        with self.assertRaisesRegex(ValueError, "Incomplete committed"):
            verification_costs(dict(decode_seconds=[]), dict(trial, blocks=[], decode_upload_bytes=[0, 0]))
        extended = dict(trial, decode=3., blocks=blocks[:2]*2 + blocks[2:],
                        decode_upload_bytes=[2**21, 2**22])
        buckets = verification_costs(dict(decode_seconds=[.125]*7), extended)
        for metric, expected in (("committed", [1, 5, 1]), ("upload_mib", [1, 5, 0]),
                                 ("target_ms", [250, 750, 250])):
            self.assertEqual([buckets[f"{phase}_{metric}"] for phase in ("first", "next3", "rest")],
                             expected)
        for override in [dict(upload_bytes=[0, 0]), dict(upload_bytes=[-1, 0]), dict(upload_bytes=[2**20]),
                         dict(target_seconds=float("nan")), dict(commit_seconds=-1), dict(target_seconds=2)]:
            with self.assertRaises(ValueError):
                verification_costs(greedy, dict(trial, blocks=[dict(blocks[0], **override), *blocks[1:]]))

    def test_prefetch_separates_demand_from_physical_traffic(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], prefill_seconds=5,
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=100)],
                   prefetch=dict(upload_bytes=100), prefill_ram=ram, decode_ram=ram)
        data = dict(prompts=[[1]], prompt_prefetch="previous-window-ram-v1", runs=[run, run])
        self.path.write_text(json.dumps(data))
        sample = summarize(self.path)["runs"][1]
        self.assertEqual((sample["hit_count"], sample["hit_bytes"], sample["upload"]), (1, 1, 100))
        run["prefetch"]["upload_bytes"] = 101
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            summarize(self.path)

    def test_prompt_swap(self):
        from inkling2_small_text import prompt_swap_bytes
        status = self.path.with_name("status")
        self.assertIsNone(prompt_swap_bytes(status))
        status.write_text("VmRSS: 9 kB\nVmSwap:\t12 kB\n")
        self.assertEqual(prompt_swap_bytes(status), 12288)
        status.write_text("VmSwap: 1 MB\n")
        with self.assertRaises(ValueError):
            prompt_swap_bytes(status)

    def test_device_slot_reuse_counts_both_formats_including_prefetch(self):
        small, large = 17915904, 32845824
        first = dict(gpu=0, expert_upload_bytes=small + large, mxfp8_upload_bytes=large,
                     reused_slots=1, evictions=3, prompt_evict_ns=99)
        second = dict(first, gpu=1, expert_upload_bytes=2 * small, mxfp8_upload_bytes=0, reused_slots=2)
        tiers = [first, second]
        slots = prompt_slots(tiers, 4)
        self.assertEqual(slots[0], dict(gpu=0, nvfp4=1, mxfp8=1, fresh=1, reused=1, freed=2, eviction_ns=99))
        self.assertEqual(slots[1]["fresh"], 0)
        for bad in (dict(gpu=0), dict(reused_slots=3), dict(evictions=1), dict(prompt_evict_ns=-1),
                    dict(mxfp8_upload_bytes=small), dict(expert_upload_bytes=2 * small + 1), dict(gpu=True)):
            with self.assertRaises(ValueError):
                prompt_slots([first, dict(second, **bad)], 4)
        with self.assertRaises(ValueError):
            prompt_slots(tiers, 3)

    def test_unused_prefetch_must_be_a_subset_of_physical_uploads(self):
        small, large = 17915904, 32845824
        tiers = [dict(misses=0, expert_upload_bytes=2 * large)]
        prediction = dict(uploads=2, upload_bytes=2 * large, unused=1, unused_bytes=large)
        row = dict(prefill_expert_tiers=tiers, prefetch=prediction)
        self.assertEqual(prompt_uploads(row), 2)
        for count, size in ((1, small), (3, 3 * large), (0, small), (True, large)):
            prediction.update(unused=count, unused_bytes=size)
            with self.assertRaises(ValueError):
                prompt_uploads(row)
        del prediction["unused"]
        with self.assertRaises(ValueError):
            prompt_uploads(row)

    def test_prefetch_yield_moves_work_without_changing_physical_loads(self):
        small, large = 17915904, 32845824
        tiers = [dict(misses=1, expert_upload_bytes=small),
                 dict(misses=1, expert_upload_bytes=large)]
        prediction = dict(uploads=0, upload_bytes=0)
        row = dict(prefill_expert_tiers=tiers, prefetch=prediction)
        self.assertEqual(prompt_uploads(row), 2)
        tiers[1]["misses"] = 0
        prediction.update(uploads=1, upload_bytes=large)
        self.assertEqual(prompt_uploads(row), 2)
        for count, size in ((1, small + 1), (2, large), (0, large), (1, 0)):
            prediction.update(uploads=count, upload_bytes=size)
            with self.assertRaises(ValueError):
                prompt_uploads(row)

        prediction.update(uploads=1, upload_bytes=large)
        tiers[0]["misses"], tiers[1]["misses"] = -1, 2
        with self.assertRaises(ValueError):
            prompt_uploads(row)

    def test_prefetch_reversal_requires_activity(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], prefill_seconds=5,
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=100)],
                   prompt_swap_bytes=[0, 0], prefill_ram=ram, decode_ram=ram)
        data = dict(prompts=[[1]], generate=1, runs=[run, run],
                    expert_placement="prompt-even-odd-parallel", prompt_eviction="previous-layer-mru-v1")
        self.path.write_text(json.dumps(data))
        candidate = self.path.with_name("candidate.json")
        paths = [self.path, candidate, self.path]
        data["prompt_prefetch"] = "previous-window-ram-v1"
        run["prefetch"] = dict(upload_bytes=0)
        candidate.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            compare_prefill(paths, prompt_prefetch=True)
        run["prefetch"]["upload_bytes"] = 100
        candidate.write_text(json.dumps(data))
        self.assertEqual(compare_prefill(paths, prompt_prefetch=True)["repeats"], 1)

        data["prefetch_min_rows"] = 8192
        self.path.write_text(json.dumps(data))
        data["prompt_prefetch"] = "previous-window-yield-v1"
        candidate.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            compare_prefill(paths, prefetch_yield=True)
        run["prefetch"]["deferred"] = 1
        candidate.write_text(json.dumps(data))
        self.assertEqual(compare_prefill(paths, prefetch_yield=True)["repeats"], 1)
        with self.assertRaises(ValueError):
            compare_prefill(paths, prefetch_yield=True, prompt_prefetch=True)
        with self.assertRaises(ValueError):
            compare_prefill([candidate, self.path, candidate], prefetch_yield=True)

        self.path.write_text(json.dumps(data))
        data["prompt_prefetch"] = "next-mx-yield-v1"
        for invalid in (0, 101):
            run["prefetch"]["early_bytes"] = invalid
            candidate.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                compare_prefill(paths, prefetch_next_mx=True)
        run["prefetch"]["early_bytes"] = 80
        candidate.write_text(json.dumps(data))
        self.assertEqual(compare_prefill(paths, prefetch_next_mx=True)["repeats"], 1)

    def test_matching_logits_cannot_hide_route_drift(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], prefill_seconds=5,
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram, prompt_trace=True)
        self.path.write_text(json.dumps(dict(prompts=[[1], [2]], generate=1, runs=[run]*4)))
        traces = [self.path.with_name(f"prompt-{i}.jsonl") for i in range(4)]
        for i, trace in enumerate(traces):
            trace.write_text(json.dumps([0, [i % 2]]))
        summarize(self.path)
        traces[2].write_text("[0,[3]]")
        with self.assertRaisesRegex(ValueError, "route drift at run 2"):
            summarize(self.path)
        traces[2].unlink()
        with self.assertRaisesRegex(ValueError, "Missing prompt route"):
            summarize(self.path)

    def test_wide_gemm_reversal(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab" * 32, decode_seconds=[], prefill_seconds=5,
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)
        paths = [self.path.with_name(f"{i}.json") for i in range(3)]
        for i, path in enumerate(paths):
            name = "lt-128-1024col-cut512-nosplit-v1" if i == 1 else "lt-128col-nosplit-v1"
            data = dict(prompts=[[1]], generate=1, runs=[run, run],
                        expert_gemm=dict(profile=name, algorithms=[[67, 67]] * 2))
            path.write_text(json.dumps(data))
        self.assertEqual(compare_prefill(paths, wide_lt=True)["repeats"], 1)
        for kwargs in ({}, dict(wide_lt=True, prompt_scan=True)):
            with self.assertRaises(ValueError):
                compare_prefill(paths, **kwargs)
        data["expert_gemm"]["algorithms"][0][1] = 68
        paths[2].write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "algorithm 67"):
            compare_prefill(paths, wide_lt=True)

    def test_prefill_reversal(self):
        ram = dict(process_storage_read_bytes=0)
        run = dict(tokens=[7], logits_sha256="ab"*32, decode_seconds=[], prefill_seconds=5,
                   expert_tiers=[dict(hits=384, misses=0, expert_upload_bytes=0)],
                   prefill_ram=ram, decode_ram=ram)
        paths = [self.path.with_name(f"{i}.json") for i in range(3)]
        for path, seconds in zip(paths, [4, 2, 6], strict=True):
            data = dict(prompts=[[1]], generate=1, runs=[run]+[dict(run, prefill_seconds=seconds)]*6)
            path.write_text(json.dumps(data))
        result = compare_prefill(paths)
        self.assertEqual(result["comparisons"][0]["paired_bootstrap_95"], [2, 2])
        self.assertEqual(result["comparisons"][1]["ratio"], 3)
        with self.assertRaisesRegex(ValueError, "placement"):
            compare_prefill(paths, prompt_ep="parallel")
        original = paths[1].read_text()
        trial = dict(json.loads(original), expert_placement="prompt-even-odd-parallel")
        paths[1].write_text(json.dumps(trial))
        with self.assertRaises(ValueError):
            compare_prefill(paths)
        self.assertEqual(compare_prefill(paths, prompt_ep="parallel"), result)
        paths[1].write_text(json.dumps(dict(trial, prefill_profile="other")))
        with self.assertRaises(ValueError):
            compare_prefill(paths, prompt_ep="parallel")
        controls = [p.read_text() for p in paths]
        for i, p in enumerate(paths):
            item = dict(json.loads(original if i == 1 else controls[i]), expert_placement="prompt-even-odd-parallel")
            if i == 1:
                item["prompt_eviction"] = "previous-layer-mru-v1"
            p.write_text(json.dumps(item))
        self.assertEqual(compare_prefill(paths, prompt_scan=True), result)
        with self.assertRaises(ValueError):
            compare_prefill(paths, prompt_scan=True, prompt_ep="parallel")
        for i, p in enumerate(paths):
            item = dict(json.loads(p.read_text()), prompt_eviction="previous-layer-mru-v1",
                        cache=dict(pin_after_mib=154 if i == 1 else 0))
            p.write_text(json.dumps(item))
        self.assertEqual(compare_prefill(paths, pin_after_mib=154), result)
        with self.assertRaises(ValueError):
            compare_prefill(paths, pin_after_mib=153)
        with self.assertRaises(ValueError):
            compare_prefill(paths, prompt_scan=True, pin_after_mib=154)
        changed = json.loads(paths[1].read_text())
        changed["cache"]["new_budget"] = 20
        paths[1].write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            compare_prefill(paths, pin_after_mib=154)
        for p, contents in zip(paths, controls, strict=True):
            p.write_text(contents)
        paths[1].write_text(original)
        with self.assertRaises(ValueError):
            compare_prefill(paths, resident_frames=True)
        paths[1].write_text(json.dumps(dict(json.loads(original), frame_mode="resident")))
        self.assertEqual(compare_prefill(paths, resident_frames=True), result)
        with self.assertRaises(ValueError):
            compare_prefill(paths, resident_frames=True, prompt_scan=True)
        with self.assertRaises(ValueError):
            compare_prefill(paths, device_rows=True)
        for i, p in enumerate(paths):
            mode = "device_rows" if i == 1 else "resident"
            p.write_text(json.dumps(dict(json.loads(p.read_text()), frame_mode=mode)))
        self.assertEqual(compare_prefill(paths, device_rows=True), result)
        with self.assertRaises(ValueError):
            compare_prefill(paths, device_rows=True, prompt_scan=True)
        for p in paths:
            p.write_text(json.dumps(dict(json.loads(p.read_text()), frame_mode="device_rows", cache={})))
        with self.assertRaises(ValueError):
            compare_prefill(paths, pin_mx=True)
        changed = json.loads(paths[1].read_text())
        changed["cache"]["pin_layers"] = list(range(40, 48))
        paths[1].write_text(json.dumps(changed))
        self.assertEqual(compare_prefill(paths, pin_mx=True), result)
        changed["cache"]["pin_after_mib"] = 1
        paths[1].write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            compare_prefill(paths, pin_mx=True)
        for p, contents in zip(paths, controls, strict=True):
            p.write_text(contents)
        paths[1].write_text(original)
        for override in [dict(frame_shadow=True), dict(frame_mode="checked"),
                         dict(prompts=[[2]]), dict(runs=data["runs"][:-1]),
                         dict(runs=[dict(run, prompt_trace=True)]*7),
                         dict(runs=[dict(run, prompt_swap_bytes=[0, 1024])]*7),
                         dict(runs=[dict(run, logits_sha256="cd"*32)]*7)]:
            paths[-1].write_text(json.dumps({**data, **override}))
            with self.assertRaises(ValueError):
                compare_prefill(paths)

    def test_denominators(self):
        result = self.read()
        self.assertEqual(result["repeat"]["decode"][0], 1)
        self.assertEqual(result["repeat"]["prefill"][0], 1.5)
        self.assertEqual(result["repeat_itl_ms"], [2000, 3000, 3000])
        self.assertEqual(result["runs"][1]["lane_tps"], [.5, 1/3])

    def test_lane_stall(self):
        self.run_data["intervals"][0] = [3.9, .1]
        result = self.read()
        self.assertEqual(result["runs"][1]["first_gap_ms"], [3900, 3000])
        self.assertEqual(result["runs"][1]["max_gap_ms"], [3900, 3000])
        self.assertEqual(result["repeat"]["wall_tps"][0], 1)
        self.run_data["wall"]["ttft"][0] = 2
        with self.assertRaises(ValueError):
            self.read()

    def test_phase_count(self):
        self.run_data["decode"]["tokens"] = 5
        with self.assertRaises(ValueError):
            self.read()

    def test_real_expert_count(self):
        self.run_data["wall"]["experts"]["hits"] -= 1
        with self.assertRaises(ValueError):
            self.read()

    def test_drift(self):
        with self.assertRaises(ValueError):
            self.read(runs=[self.run_data, dict(self.run_data, logits_sha256=["a", "c"])])

    def test_schedule_reversal(self):
        paths = [self.path.with_name(f"{i}.json") for i in range(3)]
        self.run_data["logits_sha256"] = ["ab"*32, "cd"*32]
        for path, mode in zip(paths, ("overlap", "mixed", "overlap"), strict=True):
            row = self.run_data.copy()
            if mode == "mixed":
                del row["decode"], row["prefill"]
                row["intervals"] = [[.1, 3.9], [1]]
            path.write_text(json.dumps(dict(mode=mode, prompts=[[1, 2], [3]], runs=[row]*7)))
        result = compare_schedule(paths)
        self.assertEqual(result["wall_tps"]["warm"][1][0], 1)
        self.assertEqual(result["worst_first_gap_ms"]["warm"][1][0], 1000)
        self.assertEqual(result["worst_gap_ms"]["warm"][1][0], 3900)
        self.assertNotIn("decode", summarize(paths[1], wall_only=True)["repeat"])
        data = json.loads(paths[1].read_text())
        for override in [dict(mode="overlap"), dict(runs=data["runs"][:-1]),
                         dict(prompts=[[2, 1], [3]]), dict(paired_decode=True)]:
            paths[1].write_text(json.dumps({**data, **override}))
            with self.assertRaises(ValueError):
                compare_schedule(paths)

    def test_distinct_cohort_accounting(self):
        def save(arm, filename, data):
            path = self.path.parent / arm / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))

        prompts = [[i]*128 for i in range(28)]
        settings = dict(prompts=prompts, profile="fp32", prefill_width=128, layer_cut=24)
        controls = [dict(tokens=[i, 1], logits_sha256=f"{i:064x}") for i in range(28)]
        save("reference", "generation.json", dict(settings, prompt_ids=prompts[0],
             alternate_prompt_ids=prompts[1], generate=128, prompt_turnover=True, runs=controls))
        traffic = dict(upload_bytes=1, pread_bytes=1, process_storage_read_bytes=0)
        runs = []
        for i in range(0, 28, 4):
            group = controls[i:i+4]
            t = 2 if i == 4 else 1
            timing = dict(overlap_lower_seconds=.1, experts=traffic)
            runs.append(dict(tokens=[r["tokens"] for r in group], intervals=[[t]]*4,
                             logits_sha256=[r["logits_sha256"] for r in group],
                             prefill=dict(timing, seconds=1, tokens=512),
                             decode=dict(timing, seconds=t, tokens=4),
                             wall=dict(timing, seconds=t+1, tokens=8, ttft=[1]*4)))
        for arm in ("before", "reset", "after"):
            enabled = arm == "reset"
            data = dict(settings, mode="overlap", turnover_width=4, runs=runs, paired_decode=False,
                        frequency_rows=64 if enabled else 0, frequency_cache=enabled,
                        frequency_reset=enabled, frequency_mru=enabled)
            save(arm, "pipeline.json", data)
        result = compare_turnover(self.path.parent)
        self.assertEqual(result["comparisons"]["decode"]["post_first_pooled_tps"], [24/7]*3)
        scored = json.loads((self.path.parent / "reset/pipeline.json").read_text())
        save("probe/after", "pipeline.json", scored)
        scored["joint_prompt"] = True
        for i, r in enumerate(scored["runs"], 1):
            r["tiers"] = [dict(prompt_windows=i*24)]*2
            r["prefill"].update(joint_layers=48, overlap_lower_seconds=0)
        save("probe/joint", "pipeline.json", scored)
        fresh = compare_turnover(self.path.parent, self.path.parent / "probe")
        self.assertEqual(list(fresh["samples"]), ["before", "joint", "after"])
        self.assertEqual(fresh["joint_width"], 4)
        scored["joint_width"] = 2
        for i, r in enumerate(scored["runs"], 1):
            r["tiers"] = [dict(prompt_windows=i*48)]*2
            r["prefill"].update(joint_layers=96, overlap_lower_seconds=.1)
        save("probe/joint", "pipeline.json", scored)
        paired = compare_turnover(self.path.parent, self.path.parent / "probe",
                                  self.path.parent / "probe/after")
        self.assertEqual(paired["joint_width"], 2)
        scored["runs"][-1]["tiers"][1]["prompt_windows"] -= 1
        save("probe/joint", "pipeline.json", scored)
        with self.assertRaisesRegex(ValueError, "windows"):
            compare_turnover(self.path.parent, self.path.parent / "probe")
        scored["runs"][-1]["tiers"][1]["prompt_windows"] += 1
        scored["runs"][-1]["prefill"]["overlap_lower_seconds"] = 0
        save("probe/joint", "pipeline.json", scored)
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare_turnover(self.path.parent, self.path.parent / "probe")
        scored["runs"][-1]["prefill"]["joint_layers"] = 47
        save("probe/joint", "pipeline.json", scored)
        with self.assertRaisesRegex(ValueError, "Incomplete joint"):
            compare_turnover(self.path.parent, self.path.parent / "probe")
        runs[-1]["logits_sha256"][0] = "f"*64
        save("after", "pipeline.json", data)
        with self.assertRaisesRegex(ValueError, "logit"):
            compare_turnover(self.path.parent)

    def test_admission_reversal(self):
        paths = [self.path.with_name(f"{i}.json") for i in range(3)]
        row = dict(self.run_data, logits_sha256=["ab"*32]*4,
                   tokens=[[1, 2]]*4, intervals=[[1]]*4,
                   wall=dict(tokens=8, seconds=4, ttft=[1]*4,
                             experts=dict(hits=8*384, misses=0, upload_bytes=0)),
                   prefill=dict(tokens=4, seconds=2), decode=dict(tokens=4, seconds=2))
        for path, enabled in zip(paths, [False, True, False], strict=True):
            data = dict(mode="overlap", prompts=[[i] for i in range(4)], runs=[row]*7,
                        frequency_rows=64 if enabled else 0, frequency_cache=enabled,
                        frequency_mru=enabled, frequency_reset=enabled)
            path.write_text(json.dumps(data))
        result = compare_schedule(paths, admission=True)
        self.assertEqual(result["decode"]["warm"][1][0], 2)
        paths[-1].write_text(json.dumps(dict(data, frequency_reset=True)))
        with self.assertRaises(ValueError):
            compare_schedule(paths, admission=True)

    def test_quantum_requires_matched_full_half_full(self):
        paths = [self.path.with_name(f"{i}.json") for i in range(3)]
        row = dict(self.run_data, logits_sha256=["ab"*32, "cd"*32])
        del row["decode"], row["prefill"]
        row["wall"]["experts"]["hits"] = 11 * 384
        data = dict(mode="mixed", prompts=[[1]*4, [2]*4], runs=[row]*7)
        for path, width in zip(paths, (4, 2, 4), strict=True):
            path.write_text(json.dumps(dict(data, prefill_width=width)))
        result = compare_schedule(paths, quantum=True)
        self.assertEqual(result["mean_second_token_s"]["warm"][1][0], 4)
        self.assertEqual(result["warm_upload_bytes"][1], [0, 0, 0])
        for extra in [dict(prefill_width=4), dict(prefill_width=2, mode="overlap"),
                      dict(prefill_width=2, prompts=[[2]*4, [1]*4])]:
            paths[1].write_text(json.dumps({**data, **extra}))
            with self.assertRaises(ValueError):
                compare_schedule(paths, quantum=True)

    def test_mixed(self):
        with self.assertRaises(ValueError):
            self.read(mode="mixed")


class WidthTrace(unittest.TestCase):
    def test_fused_and_separate_projections_share_one_cost_category(self):
        from analyze_small_width_trace import kernel_group
        for name in ('ifn_small_qkv_rows', 'ifn_cuda_linear_bf16_nosmem_t_kernel'):
            self.assertEqual(kernel_group(name), 'dense')

    def test_staged_exposure_preserves_kernel_overlap_and_whole_misses(self):
        from analyze_small_width_trace import stripe_exposure
        phases = [(20*i, 20*i+18, "1_experts") for i in range(48)]
        n = sum(expert_layouts()[0])
        events = [(1, 11, 0, 1, n), (2, 6, 1, None, 0),
                  (21, 31, 0, 1, n), (26, 36, 1, 1, n),
                  (41, 51, 1, 1, 2*n)]
        rows = {"1": dict(calls=1, expert_bytes=5*n, exposed_s=31e-9)}
        stripe_exposure(phases, events, rows)
        result = rows["1"]["stripes"]
        self.assertAlmostEqual(result["simultaneous_s"]*1e9, 5)
        self.assertAlmostEqual(result["isolated_s"]*1e9, 6)
        self.assertAlmostEqual(result["balanced_s"]*1e9, 15)
        self.assertAlmostEqual(result["unequal_s"]*1e9, 10)
        self.assertEqual(result["ideal_whole_saved_bytes"], n)
        with self.assertRaisesRegex(ValueError, "wrong-format"):
            stripe_exposure(phases, [(801, 811, 0, 1, n)], rows)
        with self.assertRaisesRegex(ValueError, "outside callbacks"):
            stripe_exposure(phases, events[1:], rows)

    def test_gate_wait_uses_last_local_dependency(self):
        from analyze_small_qkv import gate_times
        records = []
        for layer in range(48):
            local = ([(1, 2, 0, "qkv", 2048)] if (layer + 1) % 6 else
                     [(1, 2, 0, "k", 256), (2, 3, 0, "v", 256), (4, 5, 0, "q", 1536)])
            rows = local + [(1, 2, 1, "gate", 1536), (3, 4, 0, "ifn_small_prepare_kv", 1),
                            (4, 6, 1, "return", 55680), (7, 8, 0, "upload", 55680)]
            records.extend((10*layer+a, 10*layer+b, *rest) for a, b, *rest in sorted(rows))
        self.assertEqual(gate_times(records, True)[2],
                         dict(layers=40, projection_us=.001, late_return_us=.002, upload_gap_us=.003))
        with self.assertRaisesRegex(ValueError, "layout"):
            gate_times(records, False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            gate_times(records[:-1], True)

    def test_submission_phases_partition_fallback_and_temporal_steps(self):
        from analyze_small_width_trace import submission_phases
        spans = [(0, 481, "1"), (485, 966, "4")]
        starts = [s+10*i for s, _, _ in spans for i in range(48)]
        layers = [(s, s+1) for s in starts]
        posts = [(s+5, s+10) for s in starts]
        kernels = [(s+2, s+4) for s in starts]
        parts = submission_phases(spans, layers, posts, kernels, [(491, 493)])
        self.assertEqual(sum(b-a for a, b, _ in parts), 962)
        self.assertEqual(parts[:4], [(0, 2, "1_before"), (2, 4, "1_attention"),
                                     (4, 5, "1_after"), (5, 10, "1_no_upload")])
        self.assertEqual(parts[192], (480, 481, "1_finish"))
        self.assertEqual(parts[196:199], [(490, 491, "4_lead"), (491, 493, "4_refill"),
                                          (493, 495, "4_drain")])
        with self.assertRaisesRegex(ValueError, "attention"):
            submission_phases(spans, layers, posts, kernels[1:], [])
        with self.assertRaisesRegex(ValueError, "outside"):
            submission_phases(spans, layers, posts, kernels, [(489, 493)])

    def test_partial_advance_still_charges_full_width(self):
        from analyze_small_width_trace import classify
        steps = [(1, 10), (11, 20), (22, 29)]
        events = [([8, 9, 7], 1), ([5], 2), ([], 1)]
        self.assertEqual(classify(steps, events, [(23, 28)]),
                         [(1, 10, '4'), (11, 20, '2'), (22, 29, '1')])
        for bad in ([], [(1, 3)], [(23, 28), (30, 31)]):
            with self.assertRaises(ValueError):
                classify(steps, events, bad)
        for event in (([5], 3), ([1, 2], 1), ([], 0)):
            with self.assertRaises(ValueError):
                classify([(1, 10)], [event], [(2, 9)])

    def test_per_family_exposure_excludes_other_families_and_dma(self):
        from analyze_small_width_trace import exclusive
        events = [(0, 7, "expert"), (2, 8, "expert"), (4, 5, "copy"),
                  (6, 10, "dense"), (10, 11, "attention")]
        self.assertEqual(exclusive(events), {"expert": 5, "dense": 2, "attention": 1})


if __name__ == "__main__":
    unittest.main()
