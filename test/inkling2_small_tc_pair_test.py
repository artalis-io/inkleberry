"""Contract checks for two independent TC histories and their emission timelines."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from inkling2_small_tc_pair import (alternate, check_waves, pipeline_summary, prefetch_comparison, rank_prompt, qualify,
                                     retention_comparison, stage_comparison, stage_ownership, stage_refill_comparison, warm_rates)


class PairTest(unittest.TestCase):
    def test_rank_prompt_keeps_lru_ties_and_slots(self):
        from collections import OrderedDict
        keys = [(0, 4), (0, 2), (1, 0), (0, 6)]
        entries = OrderedDict(zip(keys, range(4)))
        rank_prompt(entries, [{4: 8, 2: 3}, {0: 3}])
        self.assertEqual(list(entries.values()), [3, 1, 2, 0])

    def test_retire_and_continue(self):
        for paired in (False, True):
            for first in (0, 1):
                calls = []
                records = [dict(tokens=[10], ttft=1), dict(tokens=[20], ttft=2)]
                def step(value, predict=True):
                    calls.append(value)
                    return value + 1

                def pair(a, b):
                    return step(a), step(b)

                with patch("inkling2_small_tc_pair.monotonic", side_effect=range(3, 10)):
                    count = alternate([step, step], records, 4, [11 + 10 * first], 0,
                                      pair if paired else None)
                self.assertEqual(count, int(paired))
                self.assertEqual(len(records[first]["tokens"]), 2)
                self.assertEqual(len(records[1-first]["tokens"]), 4)
                self.assertNotIn(11 + 10 * first, calls)
                self.assertEqual(len(calls), 4)

    def turnover_fixture(self):
        prompts = [[i] * n for i, n in enumerate([8192, 8191] + [8192]*4)]
        common = dict(prompts=prompts, frame_mode="device_rows", prompt_turnover=True,
                      cache=dict(no_peer_access=True), continuation="scalar-layer-owner-v1",
                      generate=128, prefill_width=8192, prefetch_min_rows=8192,
                      prompt_prefetch="previous-window-yield-v1")
        def tiers(n):
            return [dict(gpu=i, hits=192*n-1, misses=1, expert_upload_bytes=100,
                         pinned_upload_bytes=50, staged_upload_bytes=0) for i in range(2)]
        serial = dict(common, expert_window_rows=16384, decode_eviction="remote-layers-first-v1", runs=[])
        base = dict(common, expert_window_rows=8192, tc_interleave="stripe",
                    decode_eviction="stripe-prompt-count-slru90-v1", runs=[])
        for i, prompt in enumerate(prompts):
            row = dict(tokens=[i]*128, tc_picks=[192*len(prompt)]*2,
                       prefill_logits_sha256="b"*64, logits_sha256=str(i)*64)
            serial["runs"].append(dict(row, prefill_seconds=1, decode_seconds=[1]*127,
                                       decode_expert_tiers=tiers(127), prompt_swap_bytes=[0, 0],
                                       decode_swap_bytes=[0, 0]))
            if i % 2 == 0:
                base["runs"].append(dict(lanes=[], paired_steps=127, wall_seconds=130,
                    decode_seconds=127, decode_expert_tiers=tiers(254), swap_bytes=[0, 0, 0],
                    remote_picks=1, shared_picks=0, decode_tiles=dict(single=768*127, pair=0, tc_picks=0)))
            t = 1 + i % 2
            base["runs"][-1]["lanes"].append(dict(row, ttft=t, prefill_seconds=1,
                emissions=[t, *range(3, 130)], prefill_expert_tiers=tiers(len(prompt)), schedule="lockstep-48-v1"))
        return serial, base

    def test_pair_value_launch_requires_known_profile(self):
        serial, trial = self.turnover_fixture()
        for version in (1, 2):
            qualify(serial, dict(trial, tc_pair_attention=f"private-query-v{version}"), window8k=True)
        with self.assertRaisesRegex(ValueError, "attention profile"):
            qualify(serial, dict(trial, tc_pair_attention="private-query-v3"), window8k=True)

    def test_paired_decode_staging_provenance(self):
        serial, trial = self.turnover_fixture()
        trial["expert_pinned_mib"] = serial["expert_pinned_mib"] = 61416
        trial.update(tc_parallel_refill=True, decode_stage=dict(
            cpus=list(range(14)), pinned_mib=12, chunk_mib=1, sha256="a"*64))
        for run in trial["runs"]:
            run["parallel_refills"] = 1
            for tier in run["decode_expert_tiers"]:
                tier["staged_upload_bytes"] = 50
        qualify(serial, trial, window8k=True)
        for override in (dict(cpus=[1]*14), dict(cpus=list(range(7))), dict(pinned_mib=6),
                         dict(chunk_mib=2), dict(sha256="z"*64)):
            broken = deepcopy(trial)
            broken["decode_stage"].update(override)
            with self.assertRaisesRegex(ValueError, "paired staging"):
                qualify(serial, broken, window8k=True)
        for mutate in (lambda t: t.pop("decode_stage"),
                       lambda t: t.pop("tc_parallel_refill"),
                       lambda t: t["runs"][1]["decode_expert_tiers"][1].update(staged_upload_bytes=49),
                       lambda t: t["runs"][1]["lanes"][0]["prefill_expert_tiers"][0].update(staged_upload_bytes=1)):
            broken = deepcopy(trial)
            mutate(broken)
            with self.assertRaises(ValueError):
                qualify(serial, broken, window8k=True)

    def test_energy_excludes_startup_and_counts_useful_tokens(self):
        for data in self.turnover_fixture():
            self.assertNotIn("decode_gpu_j_per_token", warm_rates(data))
            lanes = 2 if "tc_interleave" in data else 1
            for row in data["runs"]:
                row.update(prefill_board_mj=[4096*lanes]*2, decode_board_mj=[1000*lanes, 270*lanes])
            data["runs"][0]["decode_board_mj"] = [999999, 999999]
            rates = warm_rates(data)
            self.assertEqual(rates["prefill_gpu_j_per_token"], .001)
            self.assertEqual(rates["decode_gpu_j_per_token"], .01)
            for invalid in (None, [1], [True, 1], [0, 1]):
                data["runs"][-1]["decode_board_mj"] = invalid
                with self.assertRaisesRegex(ValueError, "energy"):
                    warm_rates(data)

    def test_warm_storage_counts_both_phases_once_per_pair(self):
        serial, trial = self.turnover_fixture()
        for data in (serial, trial):
            self.assertIsNone(warm_rates(data)["process_storage_read_bytes"])
            for index, row in enumerate(data["runs"]):
                row.update(prefill_ram=dict(process_storage_read_bytes=index),
                           decode_ram=dict(process_storage_read_bytes=2*index))
            count = 14 if data is serial else 3
            self.assertEqual(warm_rates(data)["process_storage_read_bytes"],
                             dict(prefill=count, decode=2*count))
            row["prefill_ram"]["process_storage_read_bytes"] = None
            self.assertEqual(warm_rates(data)["process_storage_read_bytes"],
                             dict(prefill=None, decode=2*count))
            row["decode_ram"]["process_storage_read_bytes"] = -1
            with self.assertRaisesRegex(ValueError, "storage"):
                warm_rates(data)
            del row["decode_ram"]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                warm_rates(data)

    def test_exclusive_stage_ownership_and_head_reacquisition(self):
        run = dict(stage_trial="two-stage-handoff-v1", wall_seconds=12, decode_seconds=10,
                   lanes=[dict(emissions=[1, 9]), dict(emissions=[2, 12])],
                   stage_spans=[[[0, 2, 4], [1, 4, 6], [0, 7, 8]],
                                [[0, 4, 7], [1, 7, 9], [0, 9, 10]]])
        self.assertEqual(stage_ownership(run), dict(held_s=[7, 4], both_s=3, neither_s=2,
                                                    head_reacquire_s=1))
        for index, span in [(0, [0, 3, 7]), (1, [0, 7, 9]), (2, [0, 8, 10]),
                            (2, [0, 9, 13]), (2, [0, 9, float("nan")])]:
            bad = deepcopy(run)
            bad["stage_spans"][1][index] = span
            with self.assertRaises(ValueError):
                stage_ownership(bad)
        run["stage_spans"][0].pop()
        with self.assertRaises(ValueError):
            stage_ownership(run)

    def test_completed_copy_splits_retention_from_wait(self):
        run = dict(stage_trial="two-stage-handoff-v1", wall_seconds=12, decode_seconds=10,
                   lanes=[dict(emissions=[1, 9]), dict(emissions=[2, 12])],
                   stage_spans=[[[0, 2, 4], [1, 4, 6], [0, 7, 8]],
                                [[0, 4, 6], [1, 7, 9], [0, 9, 10]]],
                   handoff_complete=[[4], [5]], release_policy="coupled")
        stats = stage_ownership(run)
        self.assertEqual((stats["first_s"], stats["second_s"], stats["head_s"]), (3, 4, 2))
        self.assertEqual((stats["retained_s"], stats["handoff_wait_s"]), (1, 2))
        self.assertEqual(stats["fixed_service_ceiling_tps"], 2 / 5)
        for stamps in (None, [[4]], [[4], []], [[4], [4]], [[4], [7]], [[4], [float("nan")]]):
            with self.assertRaises(ValueError):
                stage_ownership(dict(run, handoff_complete=stamps))
        with self.assertRaises(ValueError):
            stage_ownership(dict(run, release_policy=None))

    def stage_fixture(self):
        serial, lru = self.turnover_fixture()
        for data in (serial, lru):
            data.update(prefill_profile="native-nvfp4x4-f32-v1", expert_window_rows=8192)
        lru.update(tc_interleave="scalar", prompt_prefetch="pair-next-layer-yield-v1",
                   decode_eviction=serial["decode_eviction"])
        for run in lru["runs"]:
            run.update(paired_steps=0, stage_trial="two-stage-handoff-v1", stage_spans=[[], []])
            for key in ("remote_picks", "shared_picks", "decode_tiles"):
                del run[key]
            for i, lane in enumerate(run["lanes"]):
                lane["emissions"] = [lane["ttft"], *(t - (1-i)*.125 for t in range(4, 131))]
                for step in range(3, 130):
                    t = step + i * .25
                    run["stage_spans"][i].extend([[0, t, t+.25], [1, t+.25, t+.5], [0, t+.5, t+.625]])
        frequency = deepcopy(lru)
        for run in frequency["runs"]:
            run["cache_trial"] = "stage-local-sqrt7"
        return serial, lru, frequency

    def staged_panels(self):
        serial, _, base = self.stage_fixture()
        for panel in (serial, base):
            panel.update(layer_cut=24, expert_pinned_mib=0, pageable_backing="private-shard-willneed-v1")
            panel["cache"]["head_on_first"] = True
        for run in base["runs"]:
            for key in ("prefill_ram", "decode_ram"):
                run[key] = dict(evictions=0, process_storage_read_bytes=0)
            for lane in run["lanes"]:
                for tier in lane["prefill_expert_tiers"]:
                    tier["pinned_upload_bytes"] = 0
            for tier in run["decode_expert_tiers"]:
                tier.update(pinned_upload_bytes=0, reused_slots=0)
        trial = deepcopy(base)
        trial["decode_stage"] = dict(cpus=list(range(14)), pinned_mib=12, chunk_mib=1, sha256="d"*64)
        for run in trial["runs"]:
            for tier in run["decode_expert_tiers"]:
                tier["staged_upload_bytes"] = tier["expert_upload_bytes"]
        return serial, base, trial

    def wide_fixture(self, width, tag):
        serial, _, panel = self.staged_panels()
        prompts = [[i] * (10+i) for i in range(2*width)]
        serial["prompts"] = panel["prompts"] = prompts
        # One transition per lane, all lane identities distinct.
        serial["generate"] = panel["generate"] = 2
        sample, group = serial["runs"][0], panel["runs"][0]
        serial["runs"], panel["runs"] = [], []
        for g in range(2):
            run = deepcopy(group)
            run.update(stage_trial=tag, cache_trial="stage-local-sqrt7-match32",
                       stage_admission="fifo", lanes=[], stage_spans=[], wall_seconds=3*width,
                       decode_seconds=2*width)
            for tier in run["decode_expert_tiers"]:
                tier.update(hits=width*192-1)
            panel["runs"].append(run)
            for i in range(width):
                j = g*width+i
                n = 192*len(prompts[j])
                control = deepcopy(sample)
                control.update(tokens=[j, j], tc_picks=[n, n], decode_seconds=[1])
                for tier in control["decode_expert_tiers"]:
                    tier.update(hits=191)
                serial["runs"].append(control)
                lane = deepcopy(group["lanes"][0])
                t = width+i
                lane.update(tokens=[j, j], tc_picks=[n, n], ttft=i+1,
                            emissions=[i+1, t+1.75])
                for tier in lane["prefill_expert_tiers"]:
                    tier.update(hits=n-1)
                run["lanes"].append(lane)
                run["stage_spans"].append([[0, t, t+.5], [1, t+.5, t+1.25], [0, t+1.5, t+1.75]])
        return serial, panel

    def grouped_fixture(self, width):
        serial, panel = self.wide_fixture(width, "two-pair-pipeline-v1" if width == 4 else "four-pair-pipeline-v1")
        panel.update(tc_interleave="stage-pairs", tc_pair_attention="private-query-v2")
        for run in panel["runs"]:
            run.update(paired_steps=width // 2, shared_picks=4,
                       decode_tiles=dict(single=384*width - 8, pair=4, tc_picks=0))
            run["stage_spans"] = run["stage_spans"][:width//2]
            run["handoff_complete"] = [[width + .5 + i] for i in range(width//2)]
            run["release_policy"] = "coupled"
            for i, lane in enumerate(run["lanes"]):
                lane["emissions"][1] = width + 1.75 + i // 2
        return serial, panel

    def test_wave_barrier_and_short_tail(self):
        run = dict(wall_seconds=20, decode_seconds=20, decode_wave_steps=2,
                   stage_spans=[], lanes=[])
        for i in range(4):
            times = [0, 1, 4] if i < 2 else [2, 3, 5]
            run["stage_spans"].append([[0, t, t+1] for t in times for _ in range(3)])
            run["lanes"].extend([dict(emissions=[0]+[t+1 for t in times]) for _ in range(2)])
        check_waves(run, 2, 3)
        with self.assertRaisesRegex(ValueError, "wave size"):
            check_waves(run, 1, 3)
        run["stage_spans"][3][6][1] = 4.9
        with self.assertRaisesRegex(ValueError, "emission barrier"):
            check_waves(run, 2, 3)

    def test_wave_tags_require_matching_schedule(self):
        serial, panel = self.grouped_fixture(8)
        for run in panel["runs"]:
            run["decode_wave_steps"] = 1
        with self.assertRaisesRegex(ValueError, "emission barrier"):
            pipeline_summary(serial, panel, 8)
        panel["runs"][0]["decode_wave_steps"] = True
        with self.assertRaisesRegex(ValueError, "configuration"):
            pipeline_summary(serial, panel, 8)

    def test_quartet_owners(self):
        serial, panel = self.grouped_fixture(8)
        panel["tc_interleave"] = "stage-quartets"
        for run in panel["runs"]:
            run.update(stage_trial="two-quartet-experiment", triples=1, shared_picks=6,
                       decode_tiles=dict(single=384*8 - 8, pair=2, quad=1, tc_picks=0))
            run["stage_spans"] = run["stage_spans"][:2]
            run["handoff_complete"] = run["handoff_complete"][:2]
            for i, lane in enumerate(run["lanes"]):
                lane["emissions"][1] = 9.75 + i // 4
        report = pipeline_summary(serial, panel, 8)
        self.assertEqual(report["rows_per_worker"], 4)
        self.assertEqual(report["ownership"][0]["transitions"], 8)
        self.assertEqual(report["expert_selections"], 8*384)
        for mutate in (lambda r: r["lanes"][2]["emissions"].__setitem__(1, 10),
                       lambda r: r.update(triples=0), lambda r: r.update(triples=3, shared_picks=8),
                       lambda r: r["decode_tiles"].update(tc_picks=1),
                       lambda r: r["decode_tiles"].update(quad=2),
                       lambda r: r.update(stage_trial="four-pair-pipeline-v1"),
                       lambda r: r["stage_spans"].pop()):
            bad = deepcopy(panel)
            mutate(bad["runs"][1])
            with self.assertRaises(ValueError):
                pipeline_summary(serial, bad, 8)

        panel["tc_interleave"] = "stage-quartets-split"
        with self.assertRaises(ValueError):
            pipeline_summary(serial, panel, 8)
        for run in panel["runs"]:
            run["stage_trial"] = "two-quartet-split-experiment"
        with self.assertRaisesRegex(ValueError, "across dispatches"):
            pipeline_summary(serial, panel, 8)
        for run in panel["runs"]:
            run.update(triples=0, shared_picks=4, decode_tiles=dict(single=384*8 - 8, pair=4, quad=0, tc_picks=0))
        self.assertEqual(pipeline_summary(serial, panel, 8)["rows_per_worker"], 4)

    def test_pair_owners(self):
        for width in (4, 8):
            serial, panel = self.grouped_fixture(width)
            report = pipeline_summary(serial, panel, width)
            self.assertEqual(report["rows_per_worker"], 2)
            self.assertEqual(report["ownership"][0]["transitions"], width)
            self.assertEqual(report["shared_expert_tiles"], 4)
            self.assertEqual(report["expert_selections"], 384*width)

    def test_mean_demand_requires_consistent_explicit_trial(self):
        serial, panel = self.grouped_fixture(8)
        for run in panel["runs"]:
            with self.assertRaises(ValueError):
                pipeline_summary(serial, panel, 8, mean_demand=True)
            run["cache_trial"] += "-mean"
        with self.assertRaises(ValueError):
            pipeline_summary(serial, panel, 8)
        report = pipeline_summary(serial, panel, 8, mean_demand=True)
        self.assertEqual(report["cache_trial"], "stage-local-sqrt7-match32-mean")

    def test_partial_group_rejected(self):
        serial, panel = self.grouped_fixture(4)
        for mutate in (lambda r: r["lanes"][3]["emissions"].__setitem__(1, 7),
                       lambda r: r.update(paired_steps=1),
                       lambda r: r.update(stage_trial="four-history-pipeline-v1"),
                       lambda r: r["decode_tiles"].update(single=1536),
                       lambda r: r["stage_spans"].pop()):
            bad = deepcopy(panel)
            mutate(bad["runs"][-1])
            with self.assertRaises(ValueError):
                pipeline_summary(serial, bad, 4)
        with self.assertRaises(ValueError):
            pipeline_summary(serial, dict(panel, tc_pair_attention="legacy"), 4)

    def test_wide_pipeline_requires_every_lane_and_correct_warm_offset(self):
        for width, tag in ((4, "four-history-pipeline-v1"), (8, "eight-history-pipeline-v1")):
            serial, panel = self.wide_fixture(width, tag)
            result = pipeline_summary(serial, panel, width)
            self.assertEqual(result["prefill_tps"], sum(map(len, panel["prompts"][width:])) / width)
            self.assertEqual(result["max_gap_ms"], [1000*(width+.75)]*width)
            self.assertEqual(result["max_progress_skew"], [1])
            self.assertEqual(result["upload_mib_per_transition_by_gpu"], [100 / width / 2**20]*2)
            for mutate in (lambda r: r["lanes"][-1].update(tokens=[0, 0]),
                           lambda r: r["stage_spans"][-1][0].__setitem__(1, width),
                           lambda r: r.update(stage_admission="mutex"),
                           lambda r: r["lanes"].pop()):
                bad = deepcopy(panel)
                mutate(bad["runs"][-1])
                with self.assertRaises(ValueError):
                    pipeline_summary(serial, bad, width)

    def test_overlap_with_copy_teams(self):
        serial, base, trial = self.staged_panels()
        result = stage_refill_comparison(serial, base, trial)
        self.assertEqual(result["control"], result["staged"])
        matched = deepcopy(trial)
        for run in matched["runs"]:
            run["cache_trial"] = "stage-local-sqrt7-match32"
            run["decode_expert_tiers"][1]["reused_slots"] = 1
        check = stage_refill_comparison(serial, trial, matched, slots=True)
        self.assertEqual(check["matched"]["fresh_slots"], [2, 0])
        with self.assertRaises(ValueError):
            stage_refill_comparison(serial, base, matched, slots=True)
        with self.assertRaises(ValueError):
            stage_refill_comparison(serial, trial, trial, slots=True)
        matched["runs"][0]["decode_expert_tiers"][0]["reused_slots"] = 2
        with self.assertRaisesRegex(ValueError, "local stage traffic"):
            stage_refill_comparison(serial, trial, matched, slots=True)
        matched["decode_stage"]["sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "matched"):
            stage_refill_comparison(serial, trial, matched, slots=True)
        with self.assertRaises(ValueError):
            stage_refill_comparison(serial, trial, base)
        for change in (lambda r: r["decode_ram"].update(evictions=1),
                       lambda r: r.pop("stage_spans"), lambda r: r.update(remote_picks=4),
                       lambda r: r["decode_expert_tiers"][1].update(staged_upload_bytes=0),
                       lambda r: r["lanes"][0].update(schedule="other")):
            broken = deepcopy(trial)
            change(broken["runs"][0])
            with self.assertRaises(ValueError):
                stage_refill_comparison(serial, base, broken)
        base["runs"][0]["decode_expert_tiers"][0]["hits"] += 1
        base["runs"][0]["decode_expert_tiers"][1]["hits"] -= 1
        with self.assertRaisesRegex(ValueError, "local stage traffic"):
            stage_refill_comparison(serial, base, trial)

    def test_stage_retention_comparison(self):
        serial, lru, frequency = self.stage_fixture()
        result = retention_comparison(serial, lru, frequency)
        self.assertEqual(result["lru"], result["frequency"])
        self.assertEqual(len(result["lru"]["pairs"]), 2)
        for key, value in (("cache_trial", None), ("stage_spans", []), ("stage_trial", None)):
            bad = deepcopy(frequency)
            bad["runs"][0][key] = value
            with self.assertRaises(ValueError):
                retention_comparison(serial, lru, bad)
        with self.assertRaises(ValueError):
            retention_comparison(serial, frequency, lru)
        with self.assertRaisesRegex(ValueError, "reference"):
            retention_comparison(dict(serial, prefill_profile="other"), lru, frequency)

    def test_stage_comparison(self):
        serial, base = self.turnover_fixture()
        serial["decode_attention"] = "contiguous-query-tile-v2"
        base.update(tc_interleave="scalar", decode_attention="contiguous-query-tile-v3",
                    decode_eviction=serial["decode_eviction"])
        for run in base["runs"]:
            run["paired_steps"] = 0
            for key in ("remote_picks", "shared_picks", "decode_tiles"):
                del run[key]
            for i, lane in enumerate(run["lanes"]):
                lane["emissions"] = [lane["ttft"], *(3.1 + i * 0.5 + j for j in range(127))]
                del lane["schedule"]
        overlap = deepcopy(base)
        for run in overlap["runs"]:
            run["stage_trial"] = "two-stage-handoff-v1"
        alternating = deepcopy([base, overlap])
        for arm in alternating:
            arm["prompt_prefetch"] = "pair-next-layer-yield-v1"
            for run in arm["runs"]:
                for lane in run["lanes"]:
                    lane["schedule"] = "lockstep-48-v1"

        def compare(arms):
            return stage_comparison(serial, [base, overlap], arms)

        reference = compare(alternating)
        self.assertEqual(len(reference), 4)
        incomplete = deepcopy(alternating)
        incomplete[1]["runs"][0]["stage_spans"] = []
        with self.assertRaisesRegex(ValueError, "Incomplete ownership"):
            compare(incomplete)
        confounded = deepcopy(alternating)
        confounded[1]["runs"][0]["cache_trial"] = "stage-local-sqrt7"
        with self.assertRaisesRegex(ValueError, "confound"):
            compare(confounded)
        same = dict(serial, decode_attention="contiguous-query-tile-v3", expert_window_rows=8192)
        self.assertEqual(stage_comparison(same, [base, overlap], alternating), reference)
        with self.assertRaisesRegex(ValueError, "reference"):
            stage_comparison(dict(same, expert_window_rows=16384), [base, overlap], alternating)
        with self.assertRaisesRegex(ValueError, "controls"):
            stage_comparison(dict(same, expert_gemm="other"), [base, overlap], alternating)
        with self.assertRaisesRegex(ValueError, "stage tag"):
            compare(alternating[::-1])
        for key, value in (("schedule", None), ("logits_sha256", "a"*64), ("ttft", 4)):
            bad = deepcopy(alternating)
            bad[1]["runs"][2]["lanes"][0][key] = value
            with self.assertRaises(ValueError):
                compare(bad)
        alternating[0]["decode_attention"] = serial["decode_attention"]
        with self.assertRaisesRegex(ValueError, "controls"):
            compare(alternating)

    def test_three_way_prompt_admission(self):
        serial, base = self.turnover_fixture()
        ahead = dict(base, prompt_prefetch="pair-next-layer-yield-v1")
        sequential = deepcopy(base)
        for run in sequential["runs"]:
            for lane in run["lanes"]:
                del lane["schedule"]
        def compare():
            return prefetch_comparison(serial, base, ahead, sequential=sequential)
        with self.assertRaises(ValueError):
            compare()
        serial["expert_window_rows"] = 8192
        result = compare()
        self.assertEqual(list(result), ["sequential", "control", "candidate"])
        self.assertEqual(result["sequential"]["second_token"], [3]*4)
        for change in (dict(prefill_width=4096), dict(prompt_prefetch="unknown")):
            with self.assertRaises(ValueError):
                prefetch_comparison(serial, base, ahead, sequential=dict(sequential, **change))
        sequential["runs"][1]["lanes"][0]["schedule"] = "lockstep-48-v1"
        with self.assertRaisesRegex(ValueError, "schedule"):
            compare()

    def test_prefetch_comparison(self):
        serial, base = self.turnover_fixture()
        trial = dict(deepcopy(base), prompt_prefetch="pair-next-layer-yield-v1")
        self.assertEqual(prefetch_comparison(serial, base, trial)["candidate"]["prompt_upload_gib"], 800/2**30)
        for key, value in (("generate", 129), ("prompt_prefetch", "unknown")):
            with self.assertRaises(ValueError):
                prefetch_comparison(serial, base, dict(trial, **{key: value}))
        trial["runs"][1]["lanes"][0]["prefill_expert_tiers"][1]["hits"] -= 1
        with self.assertRaisesRegex(ValueError, "counters"):
            prefetch_comparison(serial, base, trial)

    def test_qualify(self):
        shared = dict(prompts=[[1, 2], [3, 4, 5]], frame_mode="device_rows",
                      cache=dict(no_peer_access=True), continuation="scalar-layer-owner-v1", generate=3)
        rows = [dict(tokens=[i, 1, 2], tc_picks=[192 * n] * 2,
                     prefill_logits_sha256="b" * 64, logits_sha256=str(i) * 64)
                for i, n in enumerate((2, 3))]
        def traffic(n):
            return [dict(gpu=i, hits=384*n-1, misses=1, expert_upload_bytes=n*2**19) for i in range(2)]

        serial = dict(shared, runs=[dict(row, prefill_seconds=1, decode_seconds=[1, 1],
                                    decode_expert_tiers=traffic(1), prompt_swap_bytes=[0, 0], decode_swap_bytes=[0, 0])
                                    for row in rows] * 2)
        for paired in (False, True):
            lanes = [dict(row, ttft=1+i, prefill_seconds=1,
                          emissions=[1+i, 3 if paired else 3+i, 5 if paired else 5+i])
                     for i, row in enumerate(rows)]
            run = dict(lanes=lanes, paired_steps=2 if paired else 0,
                       wall_seconds=7, decode_seconds=5, decode_expert_tiers=traffic(2), swap_bytes=[0, 0, 0])
            trial = dict(shared, runs=[run, deepcopy(run)], tc_interleave="dense" if paired else "scalar")
            qualify(serial, trial)
            self.assertEqual(warm_rates(serial)["decode_tps"], 1)
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                warm_rates(dict(trial, runs=[dict(run, continuation_trace=True), run]))
            remote = deepcopy(trial)
            remote["decode_peer"] = "mixed-remote-hits-v1"
            for index, record in enumerate(remote["runs"], 1):
                record["peer_cumulative"] = [[index, 2 * index], [0, 0]]
            qualify(serial, remote, peer=True)
            with self.assertRaises(ValueError):
                qualify(serial, remote)
            remote["runs"][1]["peer_cumulative"][0] = [1, 3]
            with self.assertRaises(ValueError):
                qualify(serial, remote, peer=True)
            if paired:
                joint = deepcopy(trial)
                joint["tc_interleave"] = "joint"
                for record in joint["runs"]:
                    record.update(shared_picks=100, decode_tiles=dict(single=1336, pair=100, tc_picks=0))
                qualify(serial, joint)
                striped = dict(deepcopy(joint), tc_interleave="stripe", decode_eviction="stripe-lru-v1")
                local = dict(serial, decode_eviction="remote-layers-first-v1")
                with self.assertRaises(ValueError):
                    qualify(local, striped)
                for record in striped["runs"]:
                    record["remote_picks"] = 700
                qualify(local, striped)
                parallel = dict(deepcopy(striped), tc_parallel_refill=True)
                with self.assertRaises(ValueError):
                    qualify(local, parallel)
                for record in parallel["runs"]:
                    record["parallel_refills"] = 12
                qualify(local, parallel)
                qualify(local, dict(parallel, decode_eviction="stripe-prompt-count-lru-v1"))
                qualify(local, dict(parallel, decode_eviction="stripe-prompt-count-slru90-v1"))
                qualify(local, dict(parallel, decode_eviction="stripe-prompt-sqrt-lfu7-v1"))
                for policy in ("stripe-prompt-count-slru90-match32-v1", "stripe-prompt-sqrt-lfu7-match32-v1"):
                    match = dict(parallel, decode_eviction=policy)
                    with self.assertRaisesRegex(ValueError, "Slot matching"):
                        qualify(local, dict(match, reuse_slots=False))
                    with self.assertRaisesRegex(ValueError, "Slot matching"):
                        qualify(local, dict(match, reuse_slots=True, tc_parallel_refill=False))
                    qualify(dict(local, reuse_slots=True), dict(match, reuse_slots=True))
                wide = dict(local, expert_window_rows=16384, prefill_width=8192)
                compact = dict(parallel, expert_window_rows=8192, prefill_width=8192)
                with self.assertRaises(ValueError):
                    qualify(wide, compact)
                qualify(wide, compact, window8k=True)
                with self.assertRaisesRegex(ValueError, "single-window"):
                    qualify(dict(wide, prompts=[[0] * 8193, [1]]), compact, window8k=True)
                with self.assertRaises(ValueError):
                    qualify(wide, dict(compact, generate=4), window8k=True)
                with self.assertRaises(ValueError):
                    qualify(local, dict(striped, decode_eviction="remote-layers-first-v1"))
                for key in ("single", "pair", "tc_picks"):
                    bad = deepcopy(joint)
                    bad["runs"][1]["decode_tiles"][key] += 1
                    with self.assertRaises(ValueError):
                        qualify(serial, bad)
            turnover = dict(prompt_turnover=True, prompts=[*shared["prompts"], [5, 6], [7, 8, 9]])
            changing = dict(trial, **turnover)
            qualify(dict(serial, **turnover), changing)
            self.assertEqual(warm_rates(changing)["prefill_tps"], 2.5)
            turnover["prompts"][-1] = [5, 6]
            with self.assertRaises(ValueError):
                qualify(dict(serial, **turnover), changing)
            rates = warm_rates(trial)
            self.assertEqual(rates["decode_tps"], 4/5)
            self.assertEqual(rates["output_tps"], 6/7)
            self.assertEqual(rates["decode_upload_mib_per_transition"], 0.5)
            self.assertEqual(rates["itl_ms"][-1], 2000)
            invalid = deepcopy(serial)
            invalid["runs"][0]["decode_seconds"][0] = float("nan")
            with self.assertRaises(ValueError):
                qualify(invalid, trial)
            invalid = deepcopy(trial)
            invalid["runs"][1]["decode_expert_tiers"][0]["hits"] += 1
            with self.assertRaises(ValueError):
                qualify(serial, invalid)
            for key, value in (("tokens", [4, 5]), ("logits_sha256", "0" * 64),
                               ("prefill_logits_sha256", "a" * 64), ("tc_picks", [1, 2]),
                               ("emissions", [2, 2.5, 5.5]), ("ttft", 0)):
                bad = deepcopy(trial)
                bad["runs"][1]["lanes"][1][key] = value
                with self.assertRaises(ValueError):
                    qualify(serial, bad)
            with self.assertRaises(ValueError):
                qualify(serial, dict(trial, runs=[run]))


if __name__ == "__main__":
    unittest.main()
