"""Model-free coverage of the speculative acceptance contract."""

from contextlib import contextmanager, nullcontext
import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inkling2_small_verify import first_token, grouped, prefill, qualify, verify


class VerifyTest(unittest.TestCase):
    def test_mtp_trace_lifetime_and_failed_capture(self):
        from inkling2_small_text import trace_mtp

        loader = SimpleNamespace(expert_ram=SimpleNamespace(pinned=[]), prompt_demand=[])
        caches = [SimpleNamespace(entries={(0, i): 1}) for i in range(2)]
        with TemporaryDirectory() as root:
            path = Path(root) / "routes.json"
            with self.assertRaisesRegex(RuntimeError, "abort"), trace_mtp(loader, caches, path):
                raise RuntimeError("abort")
            self.assertFalse(path.exists())
            self.assertFalse(hasattr(loader, "temporal_trace"))
            self.assertTrue(all(c.trace_uploads is None for c in caches))
            with trace_mtp(loader, caches, path):
                self.assertFalse(hasattr(loader, "continuation"))
                loader.temporal_trace.append([0])
                caches[0].entries.clear()
            record = json.loads(path.read_text())
            self.assertEqual(record["initial"], [[[0, 0]], [[0, 1]]])
            self.assertEqual(record["routes"], [[0]])
            with self.assertRaises(FileExistsError), trace_mtp(loader, caches, path):
                pass
            self.assertFalse(hasattr(loader, "decode_fills"))
            self.assertTrue(all(not hasattr(c, "trace_calls") for c in caches))

    def test_token_only_requires_cached_verification(self):
        from inkling2_small_cuda_draft import proposer

        with self.assertRaisesRegex(ValueError, "requires cached"), proposer(None, None, None, token_only=True):
            pass

    def test_draft_embedding_all_bf16_patterns(self):
        from inkling2_small_cuda_draft import HIDDEN, expand_embedding

        for first in range(0, 65536, HIDDEN):
            words = (C.c_uint16 * HIDDEN)(*range(first, first + HIDDEN))
            self.assertEqual(list(expand_embedding(C.addressof(words))), [v << 16 for v in words])

    def run_case(self, limit, eos, reject=None):
        history = []
        anchors = []

        def advance(token):
            self.assertEqual(token, len(history))
            history.append(token)
            return token + 1

        def propose(anchor):
            self.assertEqual(anchor, len(history))
            anchors.append(anchor)
            ids = list(range(anchor + 1, anchor + 8))
            if reject is not None and not anchor:
                ids[reject:] = [100] * (7 - reject)
            return ids

        tokens, blocks = verify(0, limit, eos, advance, propose)
        length = min([limit] + [e + 1 for e in eos])
        self.assertEqual(tokens, list(range(length)))
        self.assertEqual(history, tokens[:-1])
        self.assertTrue(all(anchor < length - 1 for anchor in anchors))
        return blocks, anchors

    def test_prompt_chunks_leave_anchor_for_scalar_prediction(self):
        for width in (1, 2, 3, 4, 64, 128, 256, 512, 1024):
            for length in (*range(1, 17), width, width + 1, width + 2, 1024):
                prompt = list(range(length))
                seen = []

                def consume(item, predict):
                    self.assertFalse(predict)
                    chunk = [item] if width == 1 else item
                    self.assertTrue(1 <= len(chunk) <= width)
                    seen.extend(chunk)

                prefill(consume, prompt, width)
                self.assertEqual(seen, prompt[:-1])

    def test_predict_once_at_prompt_boundary(self):
        for width in (1, 2, 8, 16, 64, 1024):
            for length in (1, 2, width, width + 1, width + 2, 2 * width, 97, 4096, 8192):
                prompt = list(range(length))
                calls = []
                def step(value, predict):
                    calls.append((value, predict))
                    return 17 if predict else None

                self.assertEqual(first_token(step, prompt, width, True), 17)
                self.assertEqual([x for row, _ in calls for x in (row if isinstance(row, list) else [row])], prompt)
                self.assertEqual([flag for _, flag in calls], [False] * (len(calls) - 1) + [True])
                self.assertEqual(len(calls), (length + width - 1) // width)
                self.assertEqual(isinstance(calls[-1][0], list), bool((length - 1) % width))

    def test_projection_and_prefix_comparisons_preserve_controls(self):
        calls = []
        change = False

        @contextmanager
        def stepper(args, library, loader, lane, *, taps, inspect, dense_rows):
            calls.append(dense_rows)

            def step(token, predict):
                if predict:
                    inspect(b"score")
                    return 1

            def commit(end, keep, retained):
                self.assertEqual(end, keep)
                inspect(b"score" * retained)

            yield step if taps is None else (step, lambda xs: [1] * len(xs), commit)

        def predict(positions, taps, anchor, count):
            # A change in the unused suffix is invisible to target logits.
            return None, None, ([1] * 6 + [int(change and calls[-1])])[:count]

        with TemporaryDirectory() as directory, patch(
                "inkling2_small_cuda_draft.proposer", return_value=nullcontext(predict)):
            path = Path(directory)
            (path / "config.json").write_text("{}")
            args = SimpleNamespace(model=path, output=path, verify_mtp=None, refill_group=False,
                                   repeat=1, prompt_ids=[2, 3, 4], generate=6, layer_cut=24,
                                   compare_dense=True, target_width=2, prefill_width=4)
            loader = SimpleNamespace(shards=None, lane=lambda *args: nullcontext())
            qualify(args, None, loader, None, stepper)
            self.assertEqual(calls, [False, False, False, True, False, False])
            change = True
            with self.assertRaisesRegex(RuntimeError, "Draft drift"):
                qualify(args, None, loader, None, stepper)

            calls.clear()
            change = False
            args.compare_dense, args.compare_draft = False, True
            qualify(args, None, loader, None, stepper)
            self.assertEqual(calls, [False, True, True, True, True, False])
            report = json.loads((path / "verification.json").read_text())
            self.assertEqual([len(b["proposals"]) for b in report["runs"][3]["blocks"]], [1, 1, 0])
            self.assertEqual([len(b["proposals"]) for b in report["runs"][4]["blocks"]], [7, 7, 7])

    def test_independent_rotation_never_primes_the_same_prompt(self):
        from inkling2_small_text import PROVENANCE
        from inkling2_small_verify import cache_settings
        import hashlib

        calls = []
        cache = SimpleNamespace(uploaded=0, pinned_uploads=0)

        @contextmanager
        def stepper(args, library, loader, lane, *, taps, inspect, dense_rows):
            self.assertIsNotNone(taps)
            calls.append([])
            def step(token, predict):
                calls[-1].append(token)
                cache.uploaded += 1
                cache.pinned_uploads += token == 1
                if predict:
                    inspect(b"x")
                    return 1
            yield step

        def predict(*_):
            return None, None, [1] * 7

        with TemporaryDirectory() as directory, patch(
                "inkling2_small_cuda_draft.proposer", return_value=nullcontext(predict)):
            path = Path(directory)
            (path / "config.json").write_text("{}")
            loader = SimpleNamespace(shards=None, lane=lambda *args: nullcontext())
            settings = dict(profile="test", prompts=[[2], [3], [4], [5]], layer_cut=24,
                            prefill_width=1, generate=3, resident_dense=True, resident_router=True,
                            device_route=True, device_head=True, refill_group=False,
                            expert_lookahead=False, reuse_slots=True, expert_pinned_mib=0)
            args = SimpleNamespace(**settings, model=path, output=path, verify_mtp=None,
                                   mtp_reference=path / "control.json", repeat=8, cuda_gpu=0,
                                   second_gpu=1, expert_ram_mib=64, expert_vram_mib=32,
                                   second_vram_mib=None, reserve_vram_mib=8, slot_window=1,
                                   pin_after_mib=0, protected_percent=0, resident_group=True,
                                   prefer_pinned_victim=False)
            report = dict(PROVENANCE, **settings, cache=cache_settings(args),
                          runs=[dict(tokens=[1, 1, 1], logits_sha256=hashlib.sha256(b"xxx").hexdigest())
                                for _ in range(8)])
            def run():
                args.mtp_reference.write_text(json.dumps(report))
                qualify(args, None, loader, None, stepper, [cache])
            run()
            self.assertEqual(calls, [[i, 1, 1] for i in [2, 3, 4, 5] * 2])
            self.assertFalse(list(path.glob("prompt-*.f32")))
            data = json.loads((path / "verification.json").read_text())
            self.assertTrue(data["independent_greedy"])
            for trial in data["runs"]:
                self.assertEqual(trial["prefill_upload_bytes"], [1])
                self.assertEqual(trial["decode_upload_bytes"], [2])
                self.assertEqual(trial["prefill_pinned_bytes"], [0])
                self.assertEqual(trial["decode_pinned_bytes"], [2])
            args.pin_decode = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.pin_decode = False
            args.no_peer_access = True
            self.assertTrue(cache_settings(args)["no_peer_access"])
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.no_peer_access = False
            args.head_on_first = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.head_on_first = False
            args.split_head = True
            self.assertEqual(cache_settings(args)["head_partition"], "vocabulary-100032-v1")
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.split_head = False
            args.pin_layers = [47, 19, 47]
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            self.assertEqual(cache_settings(args)["pin_layers"], [19, 47])
            args.pin_layers = ()
            args.retain_dense = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["retain_dense"])
            args.prompt_reads = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["prompt_reads"])
            args.prompt_read_depth = 4
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertEqual(json.loads((path / "verification.json").read_text())["prompt_read_depth"], 4)
            args.lazy_pages = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["lazy_pages"])
            args.prompt_post = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["prompt_post"])
            args.prompt_last = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["prompt_last"])
            args.resident_constants = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["resident_constants"])
            args.attention_post = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["attention_post"])
            args.decode_overlap = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["decode_overlap"])
            args.decode_post = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["decode_post"])
            args.frequency_cache = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["frequency_cache"])
            args.frequency_mru = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertTrue(json.loads((path / "verification.json").read_text())["frequency_mru"])
            args.frequency_rows = 64
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            run()
            self.assertEqual(json.loads((path / "verification.json").read_text())["frequency_rows"], 64)
            args.frequency_prefill_only = True
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.frequency_prefill_only = False
            args.frequency_rows = 0
            args.frequency_cache = False
            report["cache"] = cache_settings(args)
            args.prompt_reuse = 4
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            args.prompt_reuse = 1
            report["cache"]["expert_ram_mib"] += 1
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                run()
            report["cache"] = cache_settings(args)
            report["runs"][0]["logits_sha256"] = ""
            with self.assertRaisesRegex(ValueError, "digest"):
                run()
            report["runs"][0]["logits_sha256"] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "Target drift"):
                run()

    def test_temporal_blocks(self):
        for width in range(2, 5):
            for bad in range(width):
                for stop in range(14):
                    with self.subTest(width=width, bad=bad, stop=stop):
                        history = []

                        def propose(anchor):
                            self.assertEqual(len(history), anchor)
                            return [anchor + j + 1 if j < bad else 200 for j in range(7)]

                        def evaluate(inputs):
                            self.assertLessEqual(len(inputs), width)
                            self.assertEqual(inputs[0], len(history))
                            history.extend(inputs)
                            return [t + 1 for t in inputs]

                        def commit(count, keep):
                            self.assertTrue(1 <= keep <= count)
                            del history[len(history) - count + keep:]

                        ids, blocks = grouped(0, 13, [stop], width, evaluate, commit, propose)
                        self.assertEqual(ids, list(range(min(stop + 1, 13))))
                        self.assertEqual(history, ids[:-1])
                        self.assertEqual(sum(b["rows"] - b["discarded"] for b in blocks),
                                         len(history))
                        if stop > width:
                            self.assertEqual(blocks[0]["discarded"], width - 1 - bad)
                            self.assertEqual(blocks[0]["accepted"], bad)

    def test_draft_prefix_budget_and_rejections(self):
        for width in range(2, 5):
            for limit in range(2, 14):
                for rejected in range(width):
                    def propose(anchor, count):
                        self.assertEqual(count, min(limit - anchor - 2, width - 1))
                        self.assertGreater(count, 0)
                        return [anchor + j + 1 if j < rejected else 100 for j in range(count)]

                    ids, blocks = grouped(0, limit, [], width, lambda xs: [x + 1 for x in xs],
                                          lambda *_: None, propose, prefix=True)
                    self.assertEqual(ids, list(range(limit)))
                    for block in blocks:
                        self.assertEqual(len(block["proposals"]), block["rows"] - 1)

    def test_incorrect_draft_prefix_length_rejected_before_target(self):
        for count in (0, 2, 7):
            with self.assertRaisesRegex(ValueError, "Expected 1 draft"):
                grouped(0, 3, [], 2, self.fail, self.fail, lambda *_: [1] * count, prefix=True)

    def test_incomplete_block_never_commits(self):
        with self.assertRaises(RuntimeError):
            grouped(0, 5, [], 4, lambda _: [1, 2], self.fail, lambda _: list(range(7)))

    def test_trailing_control_and_silent_logit_drift(self):
        drift = False

        @contextmanager
        def stepper(args, library, loader, lane, *, taps, inspect, dense_rows):
            def step(token, predict):
                if predict:
                    # Identical winning ID even when a non-winning score changes.
                    inspect((C.c_float * 2)(0.25 if drift and taps is not None else 0, 1))
                    return 1
            yield step

        def predict(positions, taps, anchor, count):
            self.assertEqual((positions, anchor), (3, 1))
            self.assertIsNotNone(taps)
            return None, None, [1] * 7

        with TemporaryDirectory() as directory, patch(
                "inkling2_small_cuda_draft.proposer", return_value=nullcontext(predict)):
            path = Path(directory)
            (path / "config.json").write_text("{}")
            args = SimpleNamespace(model=path, output=path, verify_mtp=None, refill_group=False, repeat=1,
                                   prompt_ids=[2, 3, 4], generate=9, layer_cut=24)
            loader = SimpleNamespace(shards=None, lane=lambda *args: nullcontext())
            qualify(args, None, loader, None, stepper)
            report = json.loads((path / "verification.json").read_text())
            self.assertEqual([r["mode"] for r in report["runs"]], ["control", "verify", "repeat"])
            drift = True
            with self.assertRaisesRegex(RuntimeError, "Target drift"):
                qualify(args, None, loader, None, stepper)

    def test_rejection_at_each_offset(self):
        for offset in range(7):
            blocks, anchors = self.run_case(20, [], offset)
            self.assertEqual(blocks[0]["accepted"], offset)
            self.assertEqual(blocks[0]["correction"], offset + 1)
            self.assertEqual(anchors[1], offset + 1)

    def test_accepted_bonus_and_terminal_boundaries(self):
        for n in range(1, 21):
            self.run_case(n, [])
            self.run_case(21, [n - 1])
            self.run_case(21, [n - 1], (n - 2) % 7)
        _, anchors = self.run_case(20, [])
        self.assertEqual(anchors, [0, 8, 16])


if __name__ == "__main__":
    unittest.main()
