"""Numerical profile accounting must preserve routing drift even if top-1 matches."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_small_tc as tc
from analyze_small_long import projections


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name) / x for x in ("ref", "tc")]
        vocab = patch.object(tc, "VOCAB", 6)
        vocab.start()
        self.addCleanup(vocab.stop)
        for i, directory in enumerate(self.paths):
            directory.mkdir()
            logits = struct.pack("<6f", 0, 1, 2, 3, 4-i, 5)
            digest = hashlib.sha256(logits).hexdigest()
            run = dict(tokens=[5], logits_sha256=digest, prompt_trace=True)
            data = dict(prompts=[[10, 11]], generate=1, runs=[run, run])
            if i:
                data["prefill_profile"] = "maya-nvfp4-f16-f32-v1"
            (directory / "generation.json").write_text(json.dumps(data))
            for j in range(2):
                (directory / f"logits-{j}.f32").write_bytes(logits)
                with (directory / f"prompt-{j}.jsonl").open("w") as stream:
                    for layer in range(48):
                        ids = list(range(8)) * 2
                        if layer == 3:
                            ids[-1] += i
                        print(json.dumps([layer, ids]), file=stream)

    def test_native_profile_identification(self):
        from inkling2_small_text import check_native_profile, NATIVE_FP4
        from types import SimpleNamespace
        for version in (None, 1, 2, 3):
            lib = SimpleNamespace()
            if version is not None:
                lib.ifn_small_cuda_nvfp4x4_version = lambda: version
            for profile in (None, "maya-nvfp4-f16-f32-v1", NATIVE_FP4):
                if version in ((1, 2) if profile == NATIVE_FP4 else (None,)):
                    self.assertEqual(check_native_profile(lib, profile), version)
                else:
                    with self.assertRaisesRegex(ValueError, "Mismatched"):
                        check_native_profile(lib, profile)

    def test_native_drift(self):
        control = dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2)
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = json.loads(path.read_text())
            data.update(checkpoint="small", revision="test", sha256="test", expert_window_rows=16384,
                        mx_profile="mxfp8-shift12-f16-f32-v1", expert_gemm=control,
                        prefill_profile="maya-nvfp4-f16-f32-v1")
            if i:
                data.update(prefill_profile="native-nvfp4x4-f32-v1", mx_gemm=control,
                            expert_gemm=dict(profile="lt-e2m1x4-128col-nosplit-v1", tile_rows=4096))
            for run in data["runs"]:
                run["tc_picks"] = [384, 384]
            path.write_text(json.dumps(data))
        row, = tc.native_drift(*self.paths)
        self.assertEqual(row["lost"], 1)
        self.assertEqual(row["lost_by_layer"][3], 1)
        self.assertGreater(row["total_variation"], 0)
        data["runs"][1]["tc_picks"][0] -= 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "dispatch"):
            tc.native_drift(*self.paths)
        data["mx_profile"] = "other"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "matched"):
            tc.native_drift(*self.paths)

    def test_direct_rotating_capture(self):
        ref, split = self.paths
        run = dict(tc_picks=[512 * 192] * 2, tokens=[5], prompt_trace=True,
                   logits_sha256=hashlib.sha256((ref / "logits-0.f32").read_bytes()).hexdigest())
        data = dict(prompts=[[10] * 512, [11] * 512], prompt_turnover=True, generate=1,
                    dense_profile="bf16-rn-direct-f32-v1", runs=[run, run], attention_tile=128)
        (ref / "generation.json").write_text(json.dumps(data))
        data.update(attention_tile=512, dense_chunk=128)
        (split / "generation.json").write_text(json.dumps(data))
        routes = "".join(json.dumps([layer, list(range(8)) * 512]) + "\n" for layer in range(48))
        for i in range(2):
            for path in self.paths:
                (path / f"prompt-{i}.jsonl").write_text(routes)
        with self.assertRaisesRegex(ValueError, "logits-0"):
            tc.compare_direct(ref, split)
        for i in range(2):
            (split / f"logits-{i}.f32").write_bytes((ref / f"logits-{i}.f32").read_bytes())
        self.assertEqual(tc.compare_direct(ref, split)["selections"], 2 * 512 * 384)
        (split / "prompt-1.jsonl").write_text(routes.replace(", 7]", ", 8]", 1))
        with self.assertRaisesRegex(ValueError, "prompt-1"):
            tc.compare_direct(ref, split)
        data["dense_chunk"] = 512
        (split / "generation.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "split"):
            tc.compare_direct(ref, split)

    def test_window_comparison(self):
        n = 8193
        for directory, width, calls in zip(self.paths, (8192, 16384), (48, 24), strict=True):
            run = dict(tc_picks=[n * 192] * 2, logits_sha256="ab" * 32,
                       prefill_expert_tiers=[dict(prompt_windows=calls)] * 2)
            data = dict(prompts=[[1] * n], runs=[run, run], generate=1, frame_mode="device_rows",
                        expert_window_rows=width, mx_profile="mxfp8-shift12-residual-f32-v1")
            (directory / "generation.json").write_text(json.dumps(data))
        with patch.object(tc, "capture", return_value=([], [])):
            self.assertEqual(tc.compare_windows(*self.paths)["tokens"], n)
            run["logits_sha256"] = "cd" * 32
            (directory / "generation.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "differ"):
                tc.compare_windows(*self.paths)
            run["prefill_expert_tiers"][0]["prompt_windows"] = 48
            (directory / "generation.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "dispatch"):
                tc.compare_windows(*self.paths)

    def test_direct_window_groups(self):
        n = 8193
        paths = [d / "generation.json" for d in self.paths]
        for path, width, calls in zip(paths, (8192, 16384), (48, 24), strict=True):
            run = dict(tc_picks=[n * 192] * 2, logits_sha256="ab" * 32,
                       prefill_expert_tiers=[dict(prompt_windows=calls)] * 2)
            data = dict(prompts=[[1] * n], runs=[run, run], generate=1, frame_mode="device_rows",
                        expert_window_rows=width, mx_profile="mxfp8-shift12-f16-f32-v1",
                        prefill_profile="maya-nvfp4-f16-f32-v1", expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            path.write_text(json.dumps(data))
        # The last two tokens select the same new experts in the two-row tail.
        routes = [[set(range(8))] * (n - 2) + [set(range(8, 16))] * 2] * 48
        with patch.object(tc, "capture", return_value=([], routes)):
            groups = tc.compare_windows(*self.paths)["expert_groups"]
            self.assertEqual(groups[8192], dict(nvfp4=640, mxfp8=128))
            self.assertEqual(groups[8192], groups[16384])
            data["prefill_profile"] = "maya-nvfp4-residual-f32-v1"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "direct"):
                tc.compare_windows(*self.paths)

    def test_single_pass_window_contract(self):
        n = 21800
        for directory, width, calls in zip(self.paths, (16384, 22016), (48, 24), strict=True):
            run = dict(tc_picks=[n * 192] * 2, logits_sha256="ab" * 32,
                       prefill_expert_tiers=[dict(prompt_windows=calls)] * 2)
            data = dict(prompts=[[1] * n], runs=[run, run], generate=1, frame_mode="device_rows",
                        expert_window_rows=width, mx_profile="mxfp8-shift12-f16-f32-v1",
                        cache=dict(no_peer_access=True), prefill_profile="maya-nvfp4-f16-f32-v1",
                        expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            path = directory / "generation.json"
            path.write_text(json.dumps(data))
        with patch.object(tc, "capture", return_value=([], [[set(range(8))] * n] * 48)):
            groups = tc.compare_windows(*self.paths, single_pass=True)["expert_groups"]
            self.assertEqual(groups[16384], dict(nvfp4=640, mxfp8=128))
            self.assertEqual(groups[22016], dict(nvfp4=320, mxfp8=64))
            with self.assertRaises(ValueError):
                tc.compare_windows(*self.paths)
            data["cache"]["no_peer_access"] = False
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unmapped"):
                tc.compare_windows(*self.paths, single_pass=True)

    def test_grouped_flash_keeps_native_profile_and_exact_routes(self):
        n = 21800
        run = dict(tc_picks=[n * 192] * 2, logits_sha256="ab" * 32)
        data = dict(prompts=[[1] * n], runs=[run, run], generate=1, attention_tile=512,
                    expert_window_rows=22016, cache=dict(no_peer_access=True),
                    attention_profile="maya-flash-f16-f32kv-v1", prefill_profile="native-nvfp4x4-f32-v1")
        (self.paths[0] / "generation.json").write_text(json.dumps(data))
        path = self.paths[1] / "generation.json"
        data["flash_group"] = 512
        path.write_text(json.dumps(data))
        with patch.object(tc, "capture"):
            with self.assertRaisesRegex(ValueError, "routes"):
                tc.compare_launches(*self.paths)
            (self.paths[1] / "prompt-0.jsonl").write_bytes((self.paths[0] / "prompt-0.jsonl").read_bytes())
            self.assertEqual(tc.compare_launches(*self.paths)["selections"], n * 384)
            for key, value in (("prefill_profile", "maya-nvfp4-f16-f32-v1"), ("flash_group", 128)):
                path.write_text(json.dumps({**data, key: value}))
                with self.assertRaises(ValueError):
                    tc.compare_launches(*self.paths)

            data["expert_gemm"] = dict(profile="lt-e2m1x4-128col-nosplit-v1", tile_rows=5504)
            (self.paths[0] / "generation.json").write_text(json.dumps(data))
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "plan"):
                tc.compare_launches(*self.paths, native_wide=True)
            data["expert_gemm"]["profile"] = "lt-e2m1x4-128-1024col-cut128-nosplit-v1"
            path.write_text(json.dumps(data))
            self.assertEqual(tc.compare_launches(*self.paths, native_wide=True)["tokens"], n)
            data["expert_gemm"]["tile_rows"] = 4096
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "scratch"):
                tc.compare_launches(*self.paths, native_wide=True)

    def test_native_single_pass_checks_both_tile_sizes_and_profile(self):
        n = 21800
        for directory, width, calls in zip(self.paths, (16384, 22016), (48, 24), strict=True):
            run = dict(tc_picks=[n * 192] * 2, logits_sha256="ab" * 32,
                       prefill_expert_tiers=[dict(prompt_windows=calls)] * 2)
            data = dict(prompts=[[1] * n], runs=[run, run], generate=1, frame_mode="device_rows",
                        expert_window_rows=width, mx_profile="mxfp8-shift12-f16-f32-v1",
                        cache=dict(no_peer_access=True), prefill_profile="native-nvfp4x4-f32-v1",
                        expert_placement="prompt-even-odd-parallel",
                        mx_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2),
                        expert_gemm=dict(profile="lt-e2m1x4-128col-nosplit-v1", tile_rows=width // 4))
            path = directory / "generation.json"
            path.write_text(json.dumps(data))
        with patch.object(tc, "capture", return_value=([], [[set(range(8))] * n] * 48)):
            result = tc.compare_windows(*self.paths, single_pass=True, native=True)
            self.assertEqual(result["selections"], n * 384)
            with self.assertRaisesRegex(ValueError, "direct"):
                tc.compare_windows(*self.paths, single_pass=True)
            data["expert_gemm"]["tile_rows"] = 4096
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "tile"):
                tc.compare_windows(*self.paths, single_pass=True, native=True)

    def test_window_panel_checks_every_repeat(self):
        n = 16384
        for directory, width in zip(self.paths, (8192, 16384), strict=True):
            runs = [dict(tc_picks=[n * 192] * 2, logits_sha256=str(i % 4) * 64,
                         prefill_expert_tiers=[dict(prompt_windows=24 * n // width)] * 2)
                    for i in range(8)]
            data = dict(prompts=[[i] * n for i in range(4)], runs=runs, generate=1, frame_mode="device_rows",
                        expert_window_rows=width, mx_profile="mxfp8-shift12-residual-f32-v1")
            path = directory / "generation.json"
            path.write_text(json.dumps(data))
        with patch.object(tc, "capture", return_value=([], [])):
            arm = tc.compare_windows(*self.paths, index=3, prompts=4)
            self.assertEqual((arm["logits_sha256"], arm["repeats"]), ("3" * 64, 2))
            runs[7]["tc_picks"] = [n * 192 - 1, n * 192 + 1]
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "dispatch"):
                tc.compare_windows(*self.paths, index=3, prompts=4)
            runs.pop()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "repeats"):
                tc.compare_windows(*self.paths, index=3, prompts=4)

    def test_timing_panel_excludes_trace_and_splits_first_encounters(self):
        ref, timed = self.paths
        run = json.loads((ref / "generation.json").read_text())["runs"][0]
        ram = dict(process_storage_read_bytes=0)
        run.update(decode_seconds=[], expert_tiers=[dict(hits=768, misses=0, expert_upload_bytes=0)],
                   tc_picks=[384, 384], prefill_ram=ram, decode_ram=ram, prompt_swap_bytes=[0, 0])
        data = dict(prompts=[[i, 1] for i in range(4)], generate=1,
                    runs=[dict(run, prefill_seconds=t) for t in (10, 1, 2, 3, 1, 1, 1, 1)])
        (ref / "generation.json").write_text(json.dumps(data))
        for i in range(8):
            for name in ("logits-{}.f32", "prompt-{}.jsonl"):
                (ref / name.format(i)).write_bytes((ref / name.format(0)).read_bytes())
            del data["runs"][i]["prompt_trace"]
        path = timed / "generation.json"
        path.write_text(json.dumps(data))
        result = tc.check_panel(ref, timed)
        self.assertEqual([result[k]["prefill"] for k in ("first", "unseen", "revisited")], [0.2, 1, 2])
        for change in (dict(prompt_trace=True), dict(prompt_swap_bytes=[0, 1]),
                       dict(tc_picks=[383, 385]), dict(logits_sha256="ba" * 32)):
            altered = data["runs"][:-1] + [dict(data["runs"][-1], **change)]
            path.write_text(json.dumps(dict(data, runs=altered)))
            with self.assertRaises(ValueError):
                tc.check_panel(ref, timed)

    def test_staged_panel_requires_both_devices_and_separate_byte_counts(self):
        ref, timed = self.paths
        run = json.loads((ref / "generation.json").read_text())["runs"][0]
        ram = dict(process_storage_read_bytes=0)
        tiers = [dict(gpu=i, hits=383, misses=1, expert_upload_bytes=100,
                      pinned_upload_bytes=30, staged_upload_bytes=50+i) for i in range(2)]
        run.update(decode_seconds=[], prefill_seconds=1, expert_tiers=tiers, prefill_expert_tiers=tiers,
                   tc_picks=[384, 384], prefill_ram=ram, decode_ram=ram, prompt_swap_bytes=[0, 0])
        data = dict(prompts=[[i, 1] for i in range(4)], generate=1, runs=[run] * 8,
                    scan_stage_mib=128, expert_pinned_mib=61432, expert_placement="prompt-even-odd-parallel")
        for i in range(8):
            for name in ("logits-{}.f32", "prompt-{}.jsonl"):
                (ref / name.format(i)).write_bytes((ref / name.format(0)).read_bytes())
        (ref / "generation.json").write_text(json.dumps(data))
        del run["prompt_trace"]
        path = timed / "generation.json"
        path.write_text(json.dumps(data))
        warm = tc.check_panel(ref, timed)["warm"]
        self.assertEqual(warm["pinned"], [210, 210])
        self.assertEqual(warm["staged"], [350, 357])
        self.assertEqual(warm["pageable"], [140, 133])
        for bad in (0, -1, 71, 0.5):
            tiers[1]["staged_upload_bytes"] = bad
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                tc.check_panel(ref, timed)
        tiers[1]["staged_upload_bytes"] = 51
        run["expert_tiers"] = list(reversed(tiers))
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "total uploads"):
            tc.check_panel(ref, timed)

    def test_router_replay(self):
        import ctypes as C
        import inkling2_small_text as fixture
        weights = (C.c_uint16 * 4)(0x3f80, 0xc000, 0xbf80, 0x4000)
        bias = (C.c_float * 2)(0.25, -0.5)
        with patch.multiple(fixture, HIDDEN=2, EXPERTS=2):
            ranks = fixture.reference_rank(struct.pack("<2f", 1, 1),
                                           C.addressof(weights), C.addressof(bias))
        self.assertAlmostEqual(ranks[0], 0.51894142137)
        self.assertAlmostEqual(ranks[1], 0.23105857863)

    def test_probe_comparison(self):
        for i, directory in enumerate(self.paths):
            ids = list(range(7)) + [7+i]
            rank = [1.0] * 7 + [0.5, 0.4+i]
            sample = dict(layer=3, position=1, ids=ids, rank=rank, inputs=[0, i])
            for j in range(2):
                (directory / f"router-{j}-3-1.json").write_text(json.dumps(sample))
        with patch.multiple(tc, HIDDEN=2, EXPERTS=9):
            probe = tc.compare(*self.paths)["router_probe"]
            self.assertEqual(probe["input_max_abs"], 1)
            self.assertTrue(all(r["matches_device"] for r in probe["fp64"]))
            (self.paths[1] / "router-1-3-1.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Non-repeatable"):
                tc.compare(*self.paths)

    def test_attention_tile_guard(self):
        from inkling2_small_text import check_attention_tile
        from types import SimpleNamespace
        host = SimpleNamespace(ifn_small_text_attention_tile=lambda: 128)
        gpu = SimpleNamespace(ifn_small_cuda_attention_tile=lambda: 128)
        check_attention_tile(host, gpu)
        wide = SimpleNamespace(ifn_small_text_attention_tile=lambda: 512,
                               ifn_small_cuda_attention_tile=lambda: 512)
        check_attention_tile(wide, wide)
        with self.assertRaisesRegex(ValueError, "attention tiles"):
            check_attention_tile(host, wide)
        check_attention_tile(None, None)
        for pair in [(host, None), (None, gpu), (host, SimpleNamespace(ifn_small_cuda_attention_tile=lambda: 64))]:
            with self.assertRaisesRegex(ValueError, "attention tiles"):
                check_attention_tile(*pair)

    def test_decode_tile_requires_qualified_continuation(self):
        from inkling2_small_text import check_attention_tile
        from types import SimpleNamespace
        for version in (1, 2, 3):
            gpu = SimpleNamespace(ifn_small_cuda_decode_tile_version=lambda: version)
            check_attention_tile(None, gpu, continuation=True)
            with self.assertRaisesRegex(ValueError, "TC continuation"):
                check_attention_tile(None, gpu)
        gpu.ifn_small_cuda_decode_tile_version = lambda: 4
        with self.assertRaisesRegex(ValueError, "TC continuation"):
            check_attention_tile(None, gpu, continuation=True)

    def test_dense_profile_guard(self):
        from inkling2_small_text import check_dense_profile
        from types import SimpleNamespace
        control = SimpleNamespace()
        candidate = SimpleNamespace(ifn_small_cuda_dense_parts=lambda: 32)
        check_dense_profile(control, False)
        check_dense_profile(candidate, True)
        direct = SimpleNamespace(ifn_small_cuda_dense_parts=lambda: 1)
        check_dense_profile(direct, True, 1)
        with self.assertRaises(ValueError):
            check_dense_profile(direct, True, 8)
        for lib, enabled in ((control, True), (candidate, False),
                             (SimpleNamespace(ifn_small_cuda_dense_parts=lambda: 16), True)):
            with self.assertRaises(ValueError):
                check_dense_profile(lib, enabled)

    def test_direct_dense_chunk_is_explicit_and_requires_wide_attention(self):
        from inkling2_small_text import check_dense_profile
        from types import SimpleNamespace
        lib = SimpleNamespace(ifn_small_cuda_dense_parts=lambda: 1, ifn_small_cuda_attention_tile=lambda: 512)
        self.assertIsNone(check_dense_profile(lib, True, 1))
        lib.ifn_small_cuda_dense_chunk = lambda: 128
        self.assertEqual(check_dense_profile(lib, True, 1), 128)
        lib.ifn_small_cuda_attention_tile = lambda: 128
        with self.assertRaisesRegex(ValueError, "dense chunk"):
            check_dense_profile(lib, True, 1)

    def test_dense_split_isolation(self):
        from inkling2_small_text import check_dense_profile
        from types import SimpleNamespace
        lib = SimpleNamespace(ifn_small_cuda_dense_parts=lambda: 8)
        check_dense_profile(lib, True, 8)
        with self.assertRaises(ValueError):
            check_dense_profile(lib, True)
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1",
                        attention_profile="maya-flash-f16-f32kv-v1", attention_tile=128,
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2),
                        expert_window_rows=8192, expert_placement="prompt-even-odd-parallel",
                        dense_profile="bf16x3-k8-f32-v1" if i else "bf16x3-k32-f32-v1")
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["dense_profile"], "bf16x3-k8-f32-v1")
        for change in (dict(expert_gemm=None), dict(attention_profile=None), dict(expert_window_rows=2048),
                       dict(mx_profile="other"), dict(expert_placement=None), dict(dense_profile="other")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def test_dense_profile_diagnostics(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1",
                        expert_window_rows=2048)
            if i:
                data["dense_profile"] = "bf16x3-k32-f32-v1"
            path.write_text(json.dumps(data))
        result = tc.compare(*self.paths)
        self.assertEqual(result["dense_profile"], "bf16x3-k32-f32-v1")
        self.assertEqual(result["changed_picks_by_layer"][3], 1)
        for change in (dict(expert_window_rows=128), dict(dense_profile="other"),
                       dict(prefill_profile="maya-nvfp4-f16-f32-v1")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def test_prefix_diagnosis(self):
        path = self.paths[0] / "generation.json"
        data = dict(prompts=[[0] * 2048, [0] * 2019 + [1] * 29], generate=1, runs=[{}] * 4)
        path.write_text(json.dumps(data))
        a = [[{0}] * 2048 for _ in range(48)]
        b = [row.copy() for row in a]
        with patch.object(tc, "capture", side_effect=lambda *args: ([], [a, b][args[-1]])):
            with self.assertRaisesRegex(ValueError, "did not change"):
                tc.prefix_diagnosis(path.parent)
            b[0][2019] = {1}
            self.assertEqual(tc.prefix_diagnosis(path.parent)["prefix_changes"], 0)
            b[12][2018] = {2}
            self.assertEqual(tc.prefix_diagnosis(path.parent),
                             dict(prefix_changes=1, suffix_changes=1,
                                  first_prefix_change=dict(layer=12, position=2018)))
            data["prompts"][1][0] = 3
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Expected two"):
                tc.prefix_diagnosis(path.parent)

    def test_fixed_algorithm_guard(self):
        from inkling2_small_text import fixed_algorithms
        from types import SimpleNamespace
        device = SimpleNamespace(lib=SimpleNamespace(), work=object())
        self.assertIsNone(fixed_algorithms(device, False))
        with self.assertRaises(ValueError):
            fixed_algorithms(device, True)
        device.lib.ifn_small_cuda_fixed_algorithm = lambda work, i: [7, 9][i]
        self.assertEqual(fixed_algorithms(device, True), [7, 9])
        with self.assertRaises(ValueError):
            fixed_algorithms(device, False)
        device.lib.ifn_small_cuda_fixed_algorithm = lambda work, i: -1
        with self.assertRaises(ValueError):
            fixed_algorithms(device, True)

    def test_peer_mapping_is_explicit_and_never_retried(self):
        from contextlib import ExitStack
        from inkling2_small_text import CudaHandoff
        for unmapped in (False, True):
            with patch("inkling2_small_text.C.CDLL") as load, ExitStack() as cleanup:
                lib = load.return_value
                selected, other = lib.ifn_small_cuda_handoff_create, lib.ifn_small_cuda_handoff_unmapped
                if unmapped:
                    selected, other = other, selected
                selected.return_value = 1
                with self.assertRaises(RuntimeError):
                    CudaHandoff(Path("probe.so"), 0, 1, cleanup, no_peer_access=unmapped)
                selected.assert_called_once()
                other.assert_not_called()

    def test_peer_integrity_checks_both_directions_outside_accounting(self):
        import ctypes as C
        from inkling2_small_text import CudaHandoff
        from types import SimpleNamespace
        def probe(handle, reverse, source, target, size):
            if reverse != drop:
                C.memmove(target, source, size)
            return 0
        handoff = CudaHandoff.__new__(CudaHandoff)
        handoff.lib = SimpleNamespace(ifn_small_cuda_handoff_probe=probe)
        handoff.handle = object()
        handoff.calls = handoff.bytes = 0
        drop = None
        handoff.verify()
        for drop, direction in enumerate(("forward", "reverse")):
            with self.assertRaisesRegex(RuntimeError, direction):
                handoff.verify()
        self.assertEqual((handoff.calls, handoff.bytes), (0, 0))

    def test_wide_gemm_build_requires_explicit_opt_in(self):
        from inkling2_small_text import fixed_algorithms
        from types import SimpleNamespace
        lib = SimpleNamespace(ifn_small_cuda_fixed_algorithm=lambda work, i: 67)
        device = SimpleNamespace(lib=lib, work=object())
        with self.assertRaisesRegex(ValueError, "Wide GEMM"):
            fixed_algorithms(device, True, True)
        lib.ifn_small_cuda_wide_lt_version = lambda: 1
        self.assertEqual(fixed_algorithms(device, True, True), [67, 67])
        for fixed, wide in ((True, False), (False, True), (False, False)):
            with self.assertRaisesRegex(ValueError, "Wide GEMM"):
                fixed_algorithms(device, fixed, wide)
        lib.ifn_small_cuda_wide_lt_version = lambda: 2
        with self.assertRaisesRegex(ValueError, "Wide GEMM"):
            fixed_algorithms(device, True, True)

    def test_flash_profile(self):
        from inkling2_small_text import check_flash_profile
        from types import SimpleNamespace
        control = SimpleNamespace()
        candidate = SimpleNamespace(ifn_small_cuda_flash_version=lambda: 1)
        check_flash_profile(control, False)
        self.assertIsNone(check_flash_profile(candidate, True))
        grouped = SimpleNamespace(ifn_small_cuda_flash_version=lambda: 1, ifn_small_cuda_flash_group=lambda: 512)
        self.assertEqual(check_flash_profile(grouped, True), 512)
        with self.assertRaises(ValueError):
            check_flash_profile(grouped, False)
        grouped.ifn_small_cuda_flash_group = lambda: 256
        with self.assertRaises(ValueError):
            check_flash_profile(grouped, True)
        for lib, enabled in ((control, True), (candidate, False),
                             (SimpleNamespace(ifn_small_cuda_flash_version=lambda: 2), True)):
            with self.assertRaises(ValueError):
                check_flash_profile(lib, enabled)
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1",
                        attention_tile=128, expert_window_rows=2048, dense_profile="bf16x3-k32-f32-v1")
            if i:
                data["attention_profile"] = "maya-flash-f16-f32kv-v1"
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["first_changed_route"]["layer"], 3)
        for change in (dict(attention_profile="other"), dict(attention_tile=64), dict(mx_profile="other")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def _mx_pair(self, **settings):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1", **settings)
            if i:
                data["mx_profile"] = "mxfp8-shift12-residual-f32-v1"
            for run in data["runs"]:
                run["tc_picks"] = [384 if i else 320] * 2
            path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "before first MXFP8"):
            tc.compare(*self.paths)
        for trace in directory.glob("prompt-*.jsonl"):
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            rows[3][1], rows[41][1] = rows[41][1], rows[3][1]
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(tc.compare(*self.paths)["first_changed_route"]["layer"], 41)
        return path, data

    def test_mx_isolated_profile(self):
        path, data = self._mx_pair(expert_window_rows=2048, dense_profile="bf16x3-k32-f32-v1")
        data["runs"][1]["tc_picks"][1] -= 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "dispatch"):
            tc.compare(*self.paths)

    def test_mx_with_fixed_expert_and_dense_profiles(self):
        path, data = self._mx_pair(
            attention_profile="maya-flash-f16-f32kv-v1", attention_tile=128,
            expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2),
            expert_window_rows=8192, expert_placement="prompt-even-odd-parallel",
            dense_profile="bf16x3-k8-f32-v1")
        self.assertEqual(tc.compare(*self.paths)["mx_profile"], data["mx_profile"])
        for change in (dict(expert_gemm=None), dict(attention_profile=None), dict(expert_window_rows=2048),
                       dict(mx_profile="other"), dict(expert_placement=None), dict(dense_profile="bf16x3-k32-f32-v1")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def test_single_component_experts(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            operand = "f16" if i else "residual"
            data = dict(json.loads(path.read_text()), prefill_profile=f"maya-nvfp4-{operand}-f32-v1",
                        mx_profile=f"mxfp8-shift12-{operand}-f32-v1", expert_window_rows=8192,
                        dense_profile="bf16x3-k8-f32-v1", attention_profile="maya-flash-f16-f32kv-v1",
                        attention_tile=128, expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            for run in data["runs"]:
                run["tc_picks"] = [384, 384]
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["first_changed_route"]["layer"], 3)
        for change in (dict(mx_profile="mxfp8-shift12-residual-f32-v1"), dict(expert_gemm=None),
                       dict(dense_profile=None), dict(expert_window_rows=2048)):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)
        data["runs"][0]["tc_picks"] = [320, 320]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "dispatch"):
            tc.compare(*self.paths)

    def test_striped_sum_requires_rank_control(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1",
                        mx_profile="mxfp8-shift12-residual-f32-v1", expert_window_rows=8192,
                        dense_profile="bf16x3-k8-f32-v1", attention_profile="maya-flash-f16-f32kv-v1",
                        attention_tile=128, expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            if i:
                data["expert_reduction"] = "stripe-f32-v1"
            for run in data["runs"]:
                run["tc_picks"] = [384, 384]
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["expert_reduction"], "stripe-f32-v1")
        for change in (dict(expert_reduction="unknown"), dict(dense_profile="bf16-rn-direct-f32-v1"),
                       dict(prefill_profile="maya-nvfp4-f16-f32-v1")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def test_direct_dense_only(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), prefill_profile="maya-nvfp4-residual-f32-v1",
                        mx_profile="mxfp8-shift12-residual-f32-v1", expert_window_rows=8192,
                        dense_profile="bf16-rn-direct-f32-v1" if i else "bf16x3-k8-f32-v1",
                        attention_profile="maya-flash-f16-f32kv-v1", attention_tile=128,
                        expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            for run in data["runs"]:
                run["tc_picks"] = [384, 384]
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["dense_profile"], "bf16-rn-direct-f32-v1")
        for change in (dict(mx_profile=None), dict(expert_gemm=None), dict(prefill_profile="maya-nvfp4-f16-f32-v1")):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)

    def test_combined_requires_direct_ranked_control(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            operand = "f16" if i else "residual"
            data = dict(json.loads(path.read_text()), prefill_profile=f"maya-nvfp4-{operand}-f32-v1",
                        mx_profile=f"mxfp8-shift12-{operand}-f32-v1", expert_window_rows=8192,
                        dense_profile="bf16-rn-direct-f32-v1", attention_profile="maya-flash-f16-f32kv-v1",
                        attention_tile=128, expert_placement="prompt-even-odd-parallel",
                        expert_gemm=dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2))
            if i:
                data["expert_reduction"] = "stripe-f32-v1"
            for run in data["runs"]:
                run["tc_picks"] = [384, 384]
            path.write_text(json.dumps(data))
        self.assertEqual(tc.compare(*self.paths)["first_changed_route"]["layer"], 3)
        control = self.paths[0] / "generation.json"
        baseline = json.loads(control.read_text())
        for change in (dict(expert_reduction="stripe-f32-v1"), dict(dense_profile="bf16x3-k8-f32-v1"),
                       dict(mx_profile="mxfp8-shift12-f16-f32-v1")):
            control.write_text(json.dumps({**baseline, **change}))
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)
        control.write_text(json.dumps(baseline))
        for trace in directory.glob("prompt-*.jsonl"):
            lines = trace.read_text().splitlines()
            lines[0] = json.dumps([0, list(range(8)) + list(range(1, 9))])
            trace.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "before first expert"):
            tc.compare(*self.paths)

    def test_oracle_drift_requires_same_checkpoint_and_prompts(self):
        for directory in self.paths:
            path = directory / "generation.json"
            data = dict(json.loads(path.read_text()), checkpoint="test", revision="abc", sha256="123")
            path.write_text(json.dumps(data))
        self.assertEqual(tc.oracle_drift(*self.paths)[0]["lost"], 1)
        for change in (dict(sha256="456"), dict(prompts=[[10, 12]]), dict(runs=data["runs"][:1])):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                tc.oracle_drift(*self.paths)

    def test_equal_winner_different_routes(self):
        result = tc.compare(*self.paths)
        self.assertEqual(result["changed_picks_by_layer"][3], 1)
        self.assertEqual(result["overlap"], 1 - 1 / 768)
        self.assertGreater(result["kl_ref_tc"], 0)
        self.assertGreater(result["total_variation"], 0)
        self.assertEqual(result["changed_picks_per_1024"], [1])
        self.assertEqual(result["first_changed_route"],
                         dict(layer=3, position=1, removed=[7], added=[8]))

    def test_incomplete_or_unstable_capture(self):
        for name in ("logits-1.f32", "prompt-0.jsonl"):
            path = self.paths[1] / name
            saved = path.read_bytes()
            path.write_bytes(saved[:-1])
            with self.assertRaises(ValueError):
                tc.compare(*self.paths)
            path.write_bytes(saved)

    def test_mismatched_windows(self):
        for i, directory in enumerate(self.paths):
            path = directory / "generation.json"
            data = json.loads(path.read_text())
            for run in data["runs"]:
                run["prefill_expert_tiers"] = [{"prompt_windows": 48 * (i + 1)}]
            path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "window counts"):
            tc.compare(*self.paths)

    def test_repeated_panel(self):
        for directory in self.paths:
            path = directory / "generation.json"
            data = json.loads(path.read_text())
            data["prompts"].append([12, 13])
            data["runs"] *= 2
            path.write_text(json.dumps(data))
            for i in (0, 1):
                for fmt in ("logits-{}.f32", "prompt-{}.jsonl"):
                    (directory / fmt.format(i+2)).write_bytes((directory / fmt.format(i)).read_bytes())
        self.assertEqual(tc.compare(*self.paths, 1)["overlap"], 1 - 1 / 768)
        with self.assertRaises(ValueError):
            tc.compare(*self.paths, 2)

    def test_profiles_cannot_be_swapped(self):
        with self.assertRaises(ValueError):
            tc.compare(*reversed(self.paths))

    def test_maya_exact_trace(self):
        rows = []
        for gpu, n in [(0, 192), (1, 128)]:
            for name, x, y in [("gather", n, 1), ("unpack", 5184, 1), ("exact_mm", 576, n//8),
                               ("swiglu", 9*n, 1), ("unpack", 2592, 1), ("exact_mm", 576, n//8),
                               ("scatter", n, 1)]:
                rows.append(("ifn_maya_" + name + "()", gpu, 2, x, y, 100))
        grid = ("ifn_small_exact_expert_linear<(bool)0, (bool)1, (bool)1, (int)4, (int)1>", 1, 2, 2304, 16, 10)
        rows.extend([grid, ("ifn_small_expert_activation()", 1, 2, 18, 64, 10), grid])
        self.assertEqual(projections(rows, 1)["picks"]["maya"], 320)
        with self.assertRaises(ValueError):
            projections(rows[:2] + rows[3:], 1)
