#!/usr/bin/env python3
"""Exercise the two-stage qualification scheduler without a model or GPU."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from unittest.mock import patch
from threading import Event, Lock
from types import SimpleNamespace
import unittest

from inkling2_small_pipeline import (Lane, check_admission, check_banks, check_pair_windows, check_traffic,
                                    expert_counters, first_gap_ownership, phase, qualify, run_pair, split_budget)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.locks = [Lock(), Lock()]
        self.banks = [object(), object()]
        self.lanes = [Lane(self.locks, self.banks) for _ in range(2)]
        for lane in self.lanes:
            lane.loader = SimpleNamespace()

    def test_prefill_contention_only_during_first_decode_waits(self):
        left, right = self.lanes
        left.spans = [(0, 0, 1), (1, 1, 2), (0, 4, 5), (1, 7, 8)]
        left.intervals = [6]
        # The peer owns each stage for three seconds but only two of
        # those seconds overlap the corresponding acquisition window.
        right.spans = [(0, 1, 4), (1, 4, 7)]
        right.intervals = []
        self.assertEqual(first_gap_ownership(self.lanes, [2, 7]), [[2, 2], None])
        left.intervals = [5]
        with self.assertRaises(ValueError):
            first_gap_ownership(self.lanes, [2, 7])

    def test_stage_budget_redistributes_only_unusable_bytes(self):
        self.assertEqual(split_budget(224, (154, 197)), (112, 112))
        self.assertEqual(split_budget(320, (154, 197)), (154, 166))
        self.assertEqual(split_budget(320, (197, 154)), (166, 154))
        self.assertEqual(split_budget(352, (154, 197)), (154, 197))
        with self.assertRaises(ValueError):
            split_budget(-1, (1, 2))

    def test_stage_peaks_and_combined_budget(self):
        mib = 1 << 20
        bank = dict(budget_bytes=2 * mib, pinned_budget_bytes=mib, peak_bytes=2 * mib)
        run = dict(expert_ram=[bank, bank.copy()], peak_pinned_bytes=[mib, mib])
        check_banks(run, 4, 2)
        for ram, pinned in ((3, 2), (4, 1)):
            with self.assertRaisesRegex(ValueError, "host budget"):
                check_banks(run, ram, pinned)
        for peak in (mib - 1, 2 * mib + 1):
            bank["peak_bytes"] = peak
            with self.assertRaisesRegex(ValueError, "stage budget"):
                check_banks(run, 4, 2)

    def test_pinned_shares_fit_their_private_ram_banks(self):
        for left in range(8):
            for right in range(8):
                for total in range(17):
                    banks = split_budget(total, (left, right))
                    self.assertEqual(sum(banks), min(total, left + right))
                    for pinned in range(total + 1):
                        pins = split_budget(pinned, banks)
                        self.assertEqual(sum(pins), min(pinned, sum(banks)))
                        for pin, bank, cap in zip(pins, banks, (left, right)):
                            self.assertTrue(0 <= pin <= bank <= cap)

    def test_overlap_with_private_frames_and_different_eos(self):
        first_in_second = Event()
        second_in_first = Event()

        def run(index, lane):
            def step(token, predict):
                self.assertIs(lane.loader.expert_ram, self.banks[0])
                if index:
                    second_in_first.set()
                src, dst = C.c_int(token), C.c_int()
                lane.copy(C.byref(src), C.byref(dst), C.sizeof(src))
                self.assertIs(lane.loader.expert_ram, self.banks[1])
                if not index:
                    first_in_second.set()
                    self.assertTrue(second_in_first.wait(5))
                return dst.value + 1 if predict else None

            lane.step = step
            if index:
                self.assertTrue(first_in_second.wait(5))
            lane.prefill([index, 10 * index])
            lane.decode(4, [2])
            return lane.tokens

        with ThreadPoolExecutor(max_workers=2) as pool:
            _, results, _ = phase(pool, self.lanes, run)
        self.assertEqual(results, [[1, 2], [11, 12, 13, 14]])
        self.assertTrue(all(not lock.locked() for lock in self.locks))

    def test_chunk_handoff_waits_for_last_private_frame(self):
        for width in (2, 3, 4, 8, 32, 64, 128):
            observed = [[], []]

            def setup(i, lane):
                lane.prefill_width = width

                def step(token, predict):
                    rows = [token] if predict else token
                    self.assertLessEqual(len(rows), width)
                    for index, value in enumerate(rows):
                        self.assertEqual(lane.stage, 0)
                        self.assertIs(lane.loader.expert_ram, self.banks[0])
                        src, dst = C.c_int(value), C.c_int()
                        lane.copy(C.byref(src), C.byref(dst), C.sizeof(src))
                        self.assertEqual(lane.stage, int(index + 1 == len(rows)))
                        observed[i].append(dst.value)
                    self.assertIs(lane.loader.expert_ram, self.banks[1])
                    return dst.value + 1 if predict else None

                lane.step = step

            prompts = [list(range(8)), list(range(10, 16))]
            for i, lane in enumerate(self.lanes):
                setup(i, lane)
            with ThreadPoolExecutor(max_workers=2) as pool:
                run = run_pair(pool, self.lanes, prompts, 3, [9], True)
            self.assertEqual(run["tokens"], [[8, 9], [16, 17, 18]])
            self.assertEqual(observed, [prompts[0] + [8], prompts[1] + [16, 17]])
            self.assertFalse(any(lock.locked() for lock in self.locks))

    def test_paired_decode_one_lane_stops_then_other_continues(self):
        left, right = self.lanes
        for lane in self.lanes:
            def scalar(token, predict, owner=lane):
                value = C.c_int(token)
                owner.copy(C.byref(value), C.byref(value), C.sizeof(value))
                return value.value + 1
            lane.step = scalar

        def pair(a, b):
            for token in (a, b):
                value = C.c_int(token)
                left.copy(C.byref(value), C.byref(value), C.sizeof(value))
            return a + 1, b + 1

        left.paired = pair
        for stop in (2, 12):
            with ThreadPoolExecutor(max_workers=2) as pool:
                snapshots = iter([dict(misses=n) for n in (30, 34, 41)])
                run = run_pair(pool, self.lanes, [[0], [10]], 4, [stop], False,
                               paired=True, counters=lambda: next(snapshots))
            self.assertEqual([run[k]["experts"]["misses"] for k in ("prefill", "decode", "wall")],
                             [4, 7, 11])
            expected = [[1, 2], [11, 12, 13, 14]] if stop == 2 else [[1, 2, 3, 4], [11, 12]]
            self.assertEqual(run["tokens"], expected)
            self.assertEqual(run["decode"]["tokens"], 4)
            self.assertFalse(any(lock.locked() for lock in self.locks))

    def test_expert_traffic_separates_ram_and_device(self):
        cache = SimpleNamespace(hits=5, misses=3, uploaded=600, pinned_uploads=200, lookahead_bytes=100,
                                evictions=2, reused=1, upload_call_ns=3)
        bank = SimpleNamespace(hits=2, misses=1, read_bytes=200, read_ns=9, pageable_ns=4,
                               pin_ns=5, wait_ns=1, storage_bytes=lambda: 4000)
        self.assertEqual(expert_counters([cache, cache], [bank, bank]),
                         dict(hits=10, misses=6, upload_bytes=1200, pinned_upload_bytes=400, lookahead_bytes=200,
                              evictions=4, reused_slots=2, ram_hits=4, ram_misses=2, pread_bytes=400,
                              pread_ns=18, pageable_ns=8, pin_ns=10, wait_ns=2,
                              upload_call_ns=6, process_storage_read_bytes=4000))
        bank.storage_bytes = lambda: None
        self.assertNotIn("process_storage_read_bytes", expert_counters([], [bank]))

    def test_traffic_validation(self):
        empty = expert_counters([], [])
        active = dict(empty, misses=1, ram_hits=1, evictions=1, reused_slots=1)
        run = dict(prefill=dict(experts=empty), decode=dict(experts=active), wall=dict(experts=active))
        check_traffic(run, True)
        with self.assertRaisesRegex(ValueError, "reuse"):
            check_traffic(run, False)
        with self.assertRaisesRegex(ValueError, "phase"):
            check_traffic(dict(run, wall=dict(experts=empty)), True)
        for name in ("upload_call_ns", "wait_ns", "process_storage_read_bytes"):
            with self.assertRaises(ValueError):
                check_traffic(dict(run, wall=dict(experts=dict(active, **{name: 1}))), True)
        for changes in (dict(reused_slots=2), dict(ram_hits=0), dict(evictions=-1), dict(lookahead_bytes=1)):
            with self.assertRaises(ValueError):
                check_traffic(dict(wall=dict(experts=dict(active, **changes))), True)

    def test_warm_ram_requires_one_fill_without_eviction(self):
        solo = dict(prompt_ids=[1], alternate_prompt_ids=[2], layer_cut=24,
                    runs=[dict(tokens=[10, 11]), dict(tokens=[20, 21])])
        def cohort(cold):
            counters = expert_counters([], [])
            counters.update(misses=2, ram_misses=2 if cold else 0, ram_hits=0 if cold else 2,
                            pread_bytes=20 if cold else 0)
            return dict(tokens=[[10, 11], [20, 21]], intervals=[[.3], [.2]],
                        peak_pinned_bytes=[0, 0],
                        expert_ram=[dict(budget_bytes=40, pinned_budget_bytes=0, peak_bytes=10,
                                         evictions=0, pread_bytes=10) for _ in range(2)],
                        wall=dict(tokens=4, seconds=2, overlap_lower_seconds=.3,
                                  ttft=[.2, 1], experts=counters))
        cold, warm = cohort(True), cohort(False)
        pair = dict(mode="mixed", prompts=[[1], [2]], layer_cut=24, runs=[cold, warm],
                    reuse_slots=False, expert_ram_mib=1, expert_pinned_mib=0)
        self.assertEqual(qualify(solo, pair, require_warm_ram=True), dict(wall=[2]))
        for changes in (dict(evictions=1), dict(pread_bytes=12, peak_bytes=12)):
            bad = cohort(False)
            bad["expert_ram"][1].update(changes)
            with self.assertRaisesRegex(ValueError, "RAM"):
                qualify(solo, dict(pair, runs=[cold, bad]), require_warm_ram=True)
        for changes in (dict(pread_bytes=1), dict(ram_hits=1, ram_misses=1)):
            bad = cohort(False)
            bad["wall"]["experts"].update(changes)
            with self.assertRaisesRegex(ValueError, "Warm RAM"):
                qualify(solo, dict(pair, runs=[cold, bad]), require_warm_ram=True)
        with self.assertRaisesRegex(ValueError, "cold RAM"):
            qualify(solo, dict(pair, runs=[warm, warm]), require_warm_ram=True)
        del pair["expert_ram_mib"]
        with self.assertRaisesRegex(ValueError, "evidence"):
            qualify(solo, pair, require_warm_ram=True)

    def test_prompt_turnover_checks_each_lane_and_its_own_timing(self):
        for width in (2, 4, 8):
            prompts = [[i] * (i + 1) for i in range(2 * width)]
            controls = [dict(tokens=[10 + i] * (i + 2), logits_sha256=f"{i:064x}")
                        for i in range(len(prompts))]
            solo = dict(prompt_ids=prompts[0], alternate_prompt_ids=prompts[1],
                        prompts=prompts, layer_cut=24, prompt_turnover=True, runs=controls)
            runs = []
            for start in (0, width):
                batch = controls[start:start + width]
                n = sum(len(r["tokens"]) - 1 for r in batch)
                runs.append(dict(tokens=[r["tokens"] for r in batch],
                                 logits_sha256=[r["logits_sha256"] for r in batch],
                                 prefill=dict(seconds=1, tokens=n, overlap_lower_seconds=.3),
                                 decode=dict(seconds=.5, tokens=n, overlap_lower_seconds=.2)))
            pair = dict(mode="overlap", prompts=prompts, turnover_width=width, layer_cut=24, runs=runs)
            self.assertEqual(qualify(solo, pair), dict(prefill=[n], decode=[2 * n]))
            if width == 8:
                for invalid in (dict(pair, mode="mixed"), dict(pair, paired_decode=True)):
                    with self.assertRaisesRegex(ValueError, "turnover"):
                        qualify(solo, invalid)
                digests = runs[-1]["logits_sha256"]
                bad = dict(runs[-1], logits_sha256=digests[:-1] + [digests[0]])
                with self.assertRaisesRegex(ValueError, "logit"):
                    qualify(solo, dict(pair, runs=[runs[0], bad]))
            with self.assertRaisesRegex(ValueError, "turnover"):
                qualify(solo, dict(pair, turnover_width=0))
            with self.assertRaisesRegex(ValueError, "turnover"):
                qualify(solo, dict(pair, runs=runs[:1]))
            with self.assertRaisesRegex(ValueError, "turnover"):
                qualify(dict(solo, prompts=prompts[:width] * 2), pair)
            with self.assertRaisesRegex(ValueError, "tokens"):
                qualify(solo, dict(pair, runs=runs[:1] * 2))
            with self.assertRaisesRegex(ValueError, "logit"):
                qualify(solo, dict(pair, runs=[runs[0], dict(runs[1], logits_sha256=runs[0]["logits_sha256"])]))
            runs[1]["prefill"]["tokens"] = runs[0]["prefill"]["tokens"]
            with self.assertRaisesRegex(ValueError, "timing"):
                qualify(solo, pair)

    def test_joint_expert_counts_exclude_retired_lanes(self):
        # Only one and three paired steps. The other three steps are scalar.
        outputs = [[1, 2], [1, 2, 3], [1] * 6, [1] * 4]
        reports = [
            dict(paired_decode=True, joint_decode=i == 1, turnover_width=4, layer_cut=24,
                 prefill_width=128, prompts=[[i] * 128 for i in range(8)],
                 runs=[dict(tokens=outputs, tiers=[dict(prompt_windows=n + offset) for _ in range(2)])
                       for offset in (0, 384)])
            for i, n in enumerate((96, 288, 384))]
        check_pair_windows(reports)
        with self.assertRaisesRegex(ValueError, "paired"):
            check_pair_windows(reports[1:] + reports[:1])
        reports[1]["runs"][1]["tiers"][1]["prompt_windows"] -= 24
        with self.assertRaisesRegex(ValueError, "window count"):
            check_pair_windows(reports)

    def test_four_distinct_controls(self):
        prompts = [[i] for i in range(4)]
        solo = dict(prompt_ids=[0], alternate_prompt_ids=[1], prompts=prompts, layer_cut=24,
                    runs=[dict(tokens=[10 + i, 20 + i], logits_sha256=str(i) * 64)
                          for i in range(4)])
        run = dict(tokens=[r["tokens"] for r in solo["runs"]],
                   logits_sha256=[r["logits_sha256"] for r in solo["runs"]],
                   prefill=dict(seconds=1, tokens=4, overlap_lower_seconds=.3),
                   decode=dict(seconds=.5, tokens=4, overlap_lower_seconds=.2))
        pair = dict(mode="overlap", prompts=prompts, paired_decode=True,
                    layer_cut=24, runs=[run, run])
        self.assertEqual(qualify(solo, pair), dict(prefill=[4], decode=[8]))
        with self.assertRaisesRegex(ValueError, "control"):
            qualify(solo, dict(pair, prompts=[[0], [1], [1], [0]]))
        run["logits_sha256"][3] = run["logits_sha256"][0]
        with self.assertRaisesRegex(ValueError, "logit"):
            qualify(solo, pair)

    def test_pair_failure_releases_stage(self):
        left, right = self.lanes
        left.tokens, right.tokens = [1], [2]

        def fail(a, b):
            value = C.c_int()
            left.copy(C.byref(value), C.byref(value), C.sizeof(value))
            raise RuntimeError("Injected paired failure")

        left.paired = fail
        with self.assertRaisesRegex(RuntimeError, "Injected"):
            left.decode_with(right, 3, [])
        self.assertEqual([left.tokens, right.tokens], [[1], [2]])
        self.assertFalse(any(lock.locked() for lock in self.locks))

    def test_bad_frame_count_releases_both_locks(self):
        lane = self.lanes[0]
        lane.prefill_width = 4
        for copies in (0, 1, 3, 5):
            def step(token, predict):
                src, dst = C.c_int(), C.c_int()
                for _ in range(copies):
                    lane.copy(C.byref(src), C.byref(dst), C.sizeof(src))

            lane.step = step
            with self.assertRaisesRegex(RuntimeError, "handoff"):
                lane.advance([1, 2, 3, 4], False)
            self.assertFalse(any(lock.locked() for lock in self.locks))
            self.assertIsNone(lane.stage)

    def test_logit_drift_with_unchanged_token_ids(self):
        solo = dict(prompt_ids=[1], alternate_prompt_ids=[2], layer_cut=24,
                    runs=[dict(tokens=[1, 2], logits_sha256="a" * 64),
                          dict(tokens=[3, 4], logits_sha256="b" * 64)])
        run = dict(tokens=[[1, 2], [3, 4]], intervals=[[.2], [.1]],
                   wall=dict(tokens=4, seconds=2, overlap_lower_seconds=.3, ttft=[.2, 1]))
        pair = dict(mode="mixed", prompts=[[1], [2]], layer_cut=24, runs=[run, run])
        with self.assertRaisesRegex(ValueError, "logit"):
            qualify(solo, pair)
        run["logits_sha256"] = ["a" * 64, "b" * 64]
        self.assertEqual(qualify(solo, pair), dict(wall=[2]))
        run["logits_sha256"][1] = "c" * 64
        with self.assertRaisesRegex(ValueError, "logit"):
            qualify(solo, pair)

    def test_replay_rejects_drift_and_missing_overlap(self):
        solo = dict(prompt_ids=[1], alternate_prompt_ids=[2, 3], layer_cut=24,
                    runs=[dict(tokens=[10, 11]), dict(tokens=[20, 21, 22])])
        run = dict(tokens=[[10, 11], [20, 21, 22]],
                   prefill=dict(seconds=1, tokens=3, overlap_lower_seconds=.3),
                   decode=dict(seconds=.5, tokens=3, overlap_lower_seconds=.1))
        pair = dict(mode="overlap", prompts=[[1], [2, 3]], layer_cut=24, runs=[run, run])
        self.assertEqual(qualify(solo, pair), dict(prefill=[3], decode=[6]))
        pair["runs"][1] = dict(run, tokens=run["tokens"][::-1])
        with self.assertRaisesRegex(ValueError, "greedy"):
            qualify(solo, pair)
        pair["runs"][1] = dict(run, decode=dict(run["decode"], overlap_lower_seconds=0))
        with self.assertRaisesRegex(ValueError, "overlap"):
            qualify(solo, pair)

    def test_pair_overlap_needs_two_groups_and_both_logit_digests(self):
        solo = dict(prompt_ids=[1], alternate_prompt_ids=[2], layer_cut=24,
                    runs=[dict(tokens=[10, 11], logits_sha256="a" * 64),
                          dict(tokens=[20, 21], logits_sha256="b" * 64)])
        for order in ([0, 1], [0, 1, 1, 0]):
            n = len(order)
            run = dict(tokens=[solo["runs"][i]["tokens"] for i in order],
                       logits_sha256=[solo["runs"][i]["logits_sha256"] for i in order],
                       prefill=dict(seconds=1, tokens=n, overlap_lower_seconds=.3),
                       decode=dict(seconds=.5, tokens=n, overlap_lower_seconds=0 if n == 2 else .2))
            pair = dict(mode="overlap", prompts=[[i + 1] for i in order], paired_decode=True,
                        layer_cut=24, runs=[run, run])
            self.assertEqual(qualify(solo, pair), dict(prefill=[n], decode=[2 * n]))
            run["logits_sha256"][-1] = "c" * 64
            with self.assertRaisesRegex(ValueError, "logit"):
                qualify(solo, pair)
            run["logits_sha256"][-1] = solo["runs"][order[-1]]["logits_sha256"]
            run["decode"]["overlap_lower_seconds"] = .1 if n == 2 else 0
            with self.assertRaisesRegex(ValueError, "overlap"):
                qualify(solo, pair)

    def test_mixed_decode_advances_before_other_prefill_completes(self):
        short, long = self.lanes
        ready, long_in_second, decoding = Event(), Event(), Event()

        def move(lane, token):
            src, dst = C.c_int(token), C.c_int()
            lane.copy(C.byref(src), C.byref(dst), C.sizeof(src))
            return dst.value + 1

        def short_step(token, predict):
            if token == 2:
                decoding.set()
            return move(short, token)

        def long_step(token, predict):
            result = move(long, token)
            if token == 10:
                long_in_second.set()
                self.assertTrue(decoding.wait(5))
            return result

        def decode(limit, eos):
            ready.set()
            self.assertTrue(long_in_second.wait(5))
            Lane.decode(short, limit, eos)

        def prefill(prompt):
            self.assertTrue(ready.wait(5))
            return Lane.prefill(long, prompt)

        short.step, short.decode = short_step, decode
        long.step, long.prefill = long_step, prefill
        prompts = [[1], [10, 11, 12]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            run = run_pair(pool, self.lanes, prompts, 4, [3], True)
        self.assertEqual(run["tokens"], [[2, 3], [13, 14, 15, 16]])
        self.assertNotIn("decode", run)
        self.assertNotIn("prefill", run)
        self.assertEqual(run["wall"]["tokens"], 6)
        self.assertTrue(all(not lock.locked() for lock in self.locks))

    def test_bounded_admission_includes_queue_and_releases_at_eos(self):
        # The second lane finishes first, the third finishes at its first token.
        wall = dict(queue_s=[0, 0, 2, 3], ttft=[1, 1, 3, 4])
        gaps = [[3], [1], [], [2]]
        check_admission(2, wall, gaps)
        for starts in ([0, 0, 1, 3], [0, 0, 2, 2.5]):
            with self.assertRaisesRegex(ValueError, "active request"):
                check_admission(2, dict(wall, queue_s=starts), gaps)
        for starts in ([0], [0, -1, 2, 3], [0, 0, 3, 3], [0, 0, float("nan"), 3]):
            with self.assertRaisesRegex(ValueError, "admission"):
                check_admission(2, dict(wall, queue_s=starts), gaps)

    def test_first_interval_includes_barrier(self):
        lane = self.lanes[0]
        lane.advance = lambda token, predict: token + 1
        with patch("inkling2_small_pipeline.monotonic", side_effect=[1, 5, 6]):
            lane.prefill([4])
            lane.decode(3, [])
        self.assertEqual(lane.intervals, [4, 1])

    def test_mixed_replay_requires_complete_timelines(self):
        solo = dict(prompt_ids=[1], alternate_prompt_ids=[2], layer_cut=24,
                    runs=[dict(tokens=[10, 11]), dict(tokens=[20, 21, 22])])
        run = dict(tokens=[[10, 11], [20, 21, 22]], intervals=[[.3], [.2, .4]],
                   wall=dict(tokens=5, seconds=2, overlap_lower_seconds=.3, ttft=[.2, 1]))
        pair = dict(mode="mixed", prompts=[[1], [2]], layer_cut=24, runs=[run, run])
        self.assertEqual(qualify(solo, pair), dict(wall=[2.5]))
        for bad in ([.1], [.2, float("nan")], [.2, .9]):
            run["intervals"][1] = bad
            with self.assertRaisesRegex(ValueError, "timeline"):
                qualify(solo, pair)

    def test_stage_failure_returns_ownership(self):
        lane = self.lanes[0]
        for stage in range(2):
            def fail(token, predict):
                if stage:
                    value = C.c_int()
                    lane.copy(C.byref(value), C.byref(value), C.sizeof(value))
                raise RuntimeError("Injected failure")

            lane.step = fail
            with self.assertRaisesRegex(RuntimeError, "Injected failure"):
                lane.advance(0, True)
            self.assertTrue(all(not lock.locked() for lock in self.locks))
        lane.step = lambda token, predict: 1
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            lane.advance(0, True)
        self.assertIsNone(lane.stage)


if __name__ == "__main__":
    unittest.main()
