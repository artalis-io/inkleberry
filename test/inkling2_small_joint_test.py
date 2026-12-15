"""Private lane state, scatter order and failure cleanup in the Small prefill probe."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest

from inkling2_small_joint import JointPrompt, Post
from inkling2_small_pipeline import Lane, run_pair
from inkling2_small_text import Loader


class JointTest(unittest.TestCase):
    def setUp(self):
        locks = [Lock(), Lock()]
        self.lanes = [Lane(locks, [None, None], 128) for _ in range(4)]
        self.calls = []
        self.failure = None

        @Post
        def post(sequence, gpu, layer, position, taps, count, source, output, stream):
            self.calls.append((sequence, gpu, layer, position, taps, count, stream))
            C.c_int.from_address(output).value = C.c_int.from_address(source).value + sequence
            return int(self.failure == sequence)

        self.joint = JointPrompt(self.lanes, [self, self], 24, 128)
        self.joint.ready = Barrier(4, self.joint.project, timeout=3)
        self.rows = [C.create_string_buffer(self.joint.stride) for _ in self.lanes]
        for i, lane in enumerate(self.lanes):
            C.c_int.from_buffer(self.rows[i]).value = 10*i
            state = SimpleNamespace(sequence=i+1, lib=SimpleNamespace(ifn_small_cuda_mlp_post=post))
            loader = SimpleNamespace(cuda_attention=[state, state], prompt_moe=None)
            loader.checked = Loader.checked.__get__(loader)
            lane.loader = loader

    def prompt(self, loader, layer, weights, bias, rows, count, post, post_callback):
        tmp = C.create_string_buffer(self.joint.stride*4)
        if post_callback(1, 0, layer, 0, 1, count, rows, C.addressof(tmp), 9):
            raise ValueError("Scatter failed")
        C.memmove(rows, tmp, len(tmp))

    def submit(self, i):
        lane = self.lanes[i]
        lane.acquire(0)
        try:
            if self.failure == "early" and i == 2:
                raise ValueError("Early failure")
            if lane.loader.prompt_moe(None, 0, 1, 2, self.rows[i], 128, i+10, 0):
                raise lane.loader.error
        finally:
            lane.release()

    def exercise(self):
        with ExitStack() as stack:
            for i, lane in enumerate(self.lanes):
                self.joint.attach(stack, i)
                lane.prefill = self.submit
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
            # The harness requires a complete 48-layer pass. Exercise just
            # one layer and make sure it refuses to advance to decode.
            run_pair(pool, self.lanes, list(range(4)), 2, [], False, joint=[self.joint])

    def test_scatter(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete joint"):
            self.exercise()
        self.assertEqual(self.calls, [(i+1, 0, 0, 0, i+10, 128, 9) for i in range(4)])
        self.assertEqual([C.c_int.from_buffer(row).value for row in self.rows], [1, 12, 23, 34])
        self.assertTrue(all(lane.loader.prompt_moe is None for lane in self.lanes))

    def check_abort(self, failure):
        self.failure = failure
        with self.assertRaises((ValueError, RuntimeError)):
            self.exercise()
        self.assertTrue(self.joint.ready.broken)
        self.assertTrue(all(lane.stage is None for lane in self.lanes))
        self.assertFalse(any(lock.locked() for lock in self.lanes[0].locks))

    def test_leading_pair_failure_unblocks_trailing_pair(self):
        groups = [JointPrompt(self.lanes[i:i+2], [self, self], 24, 128) for i in (0, 2)]
        entered = []
        def fail(i):
            entered.append(i)
            raise ValueError("No handoff")
        for lane in self.lanes:
            lane.prefill = fail
        with ThreadPoolExecutor(max_workers=4) as pool:
            with self.assertRaisesRegex(ValueError, "No handoff"):
                run_pair(pool, self.lanes, list(range(4)), 2, [], False, joint=groups)
        self.assertEqual(sorted(entered), [0, 1])
        self.assertTrue(all(g.ready.broken and g.second_stage.is_set() for g in groups))

    def test_abort_before_join(self):
        self.check_abort("early")
        self.assertEqual(self.calls, [])

    def test_abort_during_scatter(self):
        self.check_abort(2)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual([C.c_int.from_buffer(row).value for row in self.rows], [0, 10, 20, 30])
