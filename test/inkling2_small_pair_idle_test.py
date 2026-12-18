"""Synthetic schedules for Small stage-pair idle attribution."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_pair_idle import gaps, joint_windows, other_work, queued_work, second_stage_compute, split_host


class PairIdle(unittest.TestCase):
    def test_quartet_joint_ownership(self):
        def worker(tid, start, layers):
            step = [(start, start+100, tid, "ifn_pair_step")]
            return step + [(start+2*i+1, start+2*i+2, tid, "ifn_stage_joint")
                           for i in range(layers)]

        pairs = worker(0, 0, 48) + worker(1, 100, 48)
        leaders = worker(2, 0, 0) + worker(3, 100, 0)
        windows = joint_windows(pairs, 1, 4)
        self.assertEqual(list(map(len, windows)), [48, 48])
        self.assertEqual(windows[1][0], (49, 50, 0))
        self.assertEqual(joint_windows(pairs + leaders, 1, 8), windows)
        for events in [pairs, pairs[:-1]+leaders, pairs+leaders[:1]+worker(3, 100, 48),
                       pairs+leaders[:1]+[(10, 9, 3, "ifn_pair_step")]]:
            with self.assertRaises(ValueError):
                joint_windows(events, 1, 8)

    def test_other_group_readiness_cuts_exposed_dma(self):
        def worker(tid, begin, mid):
            return ([(0, mid+50, tid, "ifn_pair_step")]
                    + [(begin+2*i, begin+2*i+1, tid, "ifn_stage_joint") for i in range(24)]
                    + [(mid+2*i, mid+2*i+1, tid, "ifn_stage_joint") for i in range(24)])

        events = sorted(worker(0, 1, 50) + worker(1, 49, 100))
        windows = joint_windows(events, 1, 4)
        # Second group needs its first stage through 96, then it can use GPU 1.
        self.assertEqual(other_work(events, windows, 1, [(50, 51, 1, 1), (96, 97, 1, 1)])["next"], 1)
        # Extend the GPU 0 final callback to straddle the other group's
        # last GPU 1 callback end. A concurrent kernel hides one tick.
        windows[0][-1] = (95, 100, 1)
        activity = [(1, 2, 1, 1), (95, 99, 1, 1), (96, 100, 1, 1), (98, 99, None, 0)]
        result = other_work(events, windows, 0, activity)
        self.assertEqual(result, dict(exposed=5, unavailable=2, next=1, head=2))
        with self.assertRaisesRegex(ValueError, "crosses"):
            other_work(events, windows, 0, [(95, 101, 1, 1)])

    def test_queued_service_excludes_retention(self):
        run = dict(stage_trial="two-stage-handoff-v1", wall_seconds=12, decode_seconds=10,
                   lanes=[dict(emissions=[1, 9]), dict(emissions=[2, 12])],
                   stage_spans=[[[0, 2, 4], [1, 4, 6], [0, 7, 8]],
                                [[0, 4, 6], [1, 7, 9], [0, 9, 10]]],
                   handoff_complete=[[4], [5]], release_policy="coupled")
        self.assertEqual(queued_work(run, 1), [dict(next=2, none=1), dict(next=1, none=3)])
        run["handoff_complete"][1][0] = 7
        with self.assertRaisesRegex(ValueError, "outside"):
            queued_work(run, 1)

    def test_four_pairs_count_simultaneous_waiters_once(self):
        events = []
        for worker in range(4):
            start = worker * 100
            events.append((start, start + 100, worker, "ifn_pair_step"))
            events.extend((start + j, start + j + 1, worker, "ifn_stage_joint")
                          for j in range(1, 97, 2))
        windows = joint_windows(events, 1, 8, rows=2)
        result = other_work(events, windows, 0, [(1, 2, 1, 100), (301, 302, 1, 100)])
        self.assertEqual(result["next"], 1)
        self.assertEqual(result["unavailable"], 1)
        with self.assertRaises(ValueError):
            joint_windows(events, 1, 8, rows=4)

    def test_second_stage_compute_deduplicates_and_excludes_copies(self):
        windows = [(10*i+4, 10*i+8, 0) for i in range(48)]
        events = [(1, 4, None, 0), (2, 3, None, 0), (4, 7, None, 0), (6, 8, 1, 2),
                  (9, 12, None, 0), (240, 244, None, 0), (478, 480, None, 0)]
        self.assertEqual(second_stage_compute(windows, events), dict(first=7, expert=3, between=3, tail=2))
        for a, b in ((3, 5), (7, 9)):
            with self.assertRaisesRegex(ValueError, "crosses"):
                second_stage_compute(windows, [(a, b, None, 0)])

    def test_only_known_peer_handoff_can_cross_callback(self):
        windows = [(21, 30, 1)]
        handoff = (18, 24, 16, 2, "handoff", 92160)
        result = gaps(windows, [handoff], handoff_workers={1, 2})
        self.assertEqual(result["totals"]["resident"]["active"], 3)
        self.assertEqual(result["totals"]["resident"]["handoff_clips"], 1)
        with self.assertRaisesRegex(ValueError, "crossing"):
            gaps([(10, 20, 1)], [handoff], handoff_workers={1, 2})
        for tid, label, size in ((1, "handoff", 92160), (3, "handoff", 92160),
                                 (2, "bank", 92160), (2, "handoff", 48)):
            with self.assertRaisesRegex(ValueError, "crossing"):
                gaps(windows, [(18, 24, 16, tid, label, size)], handoff_workers={1, 2})
        with self.assertRaisesRegex(ValueError, "crossing"):
            gaps(windows, [handoff])

    def test_overlap_prequeue_and_exit(self):
        data = gaps([(10, 40, 1), (50, 60, 2)], [
            (1, 8, 0, 3, "outside", 0),
            (14, 20, 12, 1, "router", 0),
            (15, 17, 13, 1, "nested", 0),
            (19, 24, 16, 1, "bank", 65536),
            (27, 30, 21, 1, "project", 0),
            (43, 45, 40, 1, "outside", 0),
            (52, 60, 52, 2, "resident", 0),
        ])
        self.assertEqual(data["totals"]["refill"], dict(
            host=2, submitted=5, exit=10, wall=30, active=13, calls=1, bytes=65536))
        self.assertEqual(data["edges"]["bank -> project"], dict(count=1, host=0, gap=3))
        self.assertEqual(data["totals"]["resident"], dict(
            host=2, submitted=0, exit=0, wall=10, active=8, calls=1))

    def test_interleaved_handoff_and_descriptor_spans(self):
        spans = {1: []}
        gaps([(10, 40, 1)], [(11, 12, 9, 2, "handoff", 92160),
                             (14, 17, 12, 1, "copy1:48", 48),
                             (27, 30, 25, 1, "copy1:48", 48)], spans)
        self.assertEqual(spans[1], [(17, 25)])
        self.assertEqual(split_host(spans[1], [(13, 18, "sync"), (20, 27, "info")]),
                         {"sync": 1, "info": 5})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            split_host(spans[1], [(13, 18, "sync"), (17, 22, "info")])

    def test_reject_incomplete_or_ambiguous(self):
        for ops in ([], [(9, 12, 8, 1)], [(14, 21, 11, 1)], [(14, 17, 9, 1)],
                    [(14, 17, 16, 1)], [(14, 17, 12, 2)], [(14, 17, 13, 1), (12, 13, 11, 1)]):
            with self.subTest(ops=ops), self.assertRaises(ValueError):
                gaps([(10, 20, 1)], [(*op, "kernel", 0) for op in ops])
        with self.assertRaisesRegex(ValueError, "ownership"):
            gaps([(10, 20, 1), (19, 30, 1)], [(12, 18, 11, 1, "kernel", 0)])
