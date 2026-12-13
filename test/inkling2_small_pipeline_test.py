#!/usr/bin/env python3
"""Exercise the two-stage qualification scheduler without a model or GPU."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from threading import Event, Lock
from types import SimpleNamespace
import unittest

from inkling2_small_pipeline import Lane, phase, qualify


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.locks = [Lock(), Lock()]
        self.banks = [object(), object()]
        self.lanes = [Lane(self.locks, self.banks) for _ in range(2)]
        for lane in self.lanes:
            lane.loader = SimpleNamespace()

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
