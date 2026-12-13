"""Model-free coverage of the speculative acceptance contract."""

from contextlib import contextmanager, nullcontext
import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inkling2_small_verify import grouped, qualify, verify


class VerifyTest(unittest.TestCase):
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

    def test_incomplete_block_never_commits(self):
        with self.assertRaises(RuntimeError):
            grouped(0, 5, [], 4, lambda _: [1, 2], self.fail, lambda _: list(range(7)))

    def test_trailing_control_and_silent_logit_drift(self):
        drift = False

        @contextmanager
        def stepper(args, library, loader, lane, *, taps, inspect):
            def step(token, predict):
                if predict:
                    # Identical winning ID even when a non-winning score changes.
                    inspect((C.c_float * 2)(0.25 if drift and taps is not None else 0, 1))
                    return 1
            yield step

        def predict(positions, taps, anchor):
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
