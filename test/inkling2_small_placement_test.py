"""Accounting and capture checks for isolated Small placement replay."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_placement import placement, replay, windows, handoff, transition
from analyze_small_routes import Cache
from inkling2_small_blocks import resident_bytes
from summarize_small_placement import profile, summarize, resident_groups


class Placement(unittest.TestCase):
    def test_splits(self):
        trace = [(0, list(range(8))*2), (47, list(range(8)))]
        plans = placement(trace)
        budgets = [8 * resident_bytes(47)] * 2
        whole = replay(trace, plans["layer"], budgets)
        self.assertEqual(whole["picks"], [16, 8])
        self.assertEqual(whole["peer_payload"], 0)
        self.assertEqual(whole["uploaded"], [8*resident_bytes(0), 8*resident_bytes(47)])
        for name in ("stripe", "balanced"):
            self.assertTrue(all(sum(row) == 192 for row in plans[name]))
            result = replay(trace, plans[name], budgets)
            self.assertEqual(result["sum_window_max_picks"], 12)
            self.assertEqual(result["peer_payload"], (3 + 12)*4608*4)
            self.assertEqual(result["sum_window_max_upload"]*2, sum(whole["uploaded"]))
            self.assertEqual(sum(result["uploaded"]), sum(whole["uploaded"]))

    def test_wrong_device_reload(self):
        step = [list(range(8)) for _ in range(48)]
        trace = list(enumerate(step))
        plans = placement(trace)
        caps = [1 << 34] * 2
        caches = [Cache(n, resident_bytes) for n in caps]
        replay(trace, plans["stripe"], caps, caches=caches)
        with self.assertRaises(ValueError):
            replay(trace, plans["stripe"], caps, caches=caches)
        from copy import deepcopy
        keep, = transition(deepcopy(caches), [step], plans["stripe"])
        self.assertEqual((keep["upload"], keep["hits"], keep["peer"]), (0, 384, 48*5*4608*4))
        borrow, = transition(deepcopy(caches), [step], plans["layer"], policy="borrow")
        self.assertEqual((borrow["hits"], borrow["peer"], borrow["upload"]), (384, keep["peer"], 0))
        self.assertEqual(borrow["moved"], 0)
        moved = deepcopy(caches)
        before = sum(c.bytes for c in moved)
        one, two = transition(moved, [step, step], plans["layer"], policy="migrate")
        self.assertEqual((one["upload"], two["upload"], two["moved"]), (0, 0, 0))
        self.assertEqual(sum(c.bytes for c in moved), before)
        for gpu, cache in enumerate(moved):
            self.assertEqual(cache.bytes, sum(cache.entries.values()))
            self.assertTrue(all(int(layer >= 24) == gpu for layer, _ in cache.entries))
        first, second = transition(caches, [step, step], plans["layer"])
        self.assertEqual(first["wrong_device"], one["moved"])
        self.assertEqual(first["hits"], 192)
        self.assertEqual(first["wrong_device"], 4*sum(resident_bytes(i) for i in range(48)))
        self.assertEqual(first["upload"], first["wrong_device"])
        self.assertEqual((second["upload"], second["hits"], second["peer"]), (0, 384, 0))
        with self.assertRaises(ValueError):
            transition(caches, [step[:-1]], plans["stripe"])
        with self.assertRaises(ValueError):
            list(handoff(trace, plans, caps))

    def test_budget(self):
        trace = [(0, list(range(8)))]
        with self.assertRaises(ValueError):
            replay(trace, placement(trace)["stripe"], [3*resident_bytes(0)]*2)

    def test_sweeps(self):
        rows = [(rep, 0, mode, 20 if rep < 0 else 4-mode)
                for rep in range(-1, 6) for mode in range(3)]
        self.assertEqual(summarize(rows, 1)["balanced"]["interval"], [2, 2])
        staged = summarize(rows, 1, staging=True)
        concurrent = summarize(rows, 1, concurrent=True)
        self.assertEqual(concurrent["concurrent"], staged["staged"])
        with self.assertRaises(ValueError):
            summarize(rows, 1, concurrent=True, staging=True)
        self.assertNotIn("balanced", staged)
        self.assertEqual(staged["staged"]["vs_stripe_interval"], [1.5, 1.5])
        for bad in (rows[:-1], rows+[rows[-1]], [(0, 0, -1, 1)], [(1, 0, 1, float("nan"))]):
            with self.assertRaises(ValueError):
                summarize(bad, 1)

    def test_resident_groups(self):
        rows = [(rep, 0, batch, mode, (2-mode)/batch if rep >= 0 else 50)
                for rep in range(-1, 6) for batch in (1, 2, 4, 8) for mode in (0, 1)]
        group = resident_groups(rows, 1)["stripe_4"]
        self.assertEqual(group["vs_layer"], [2, 2, 2])
        self.assertEqual(group["vs_single"], [4, 4, 4])
        for bad in (rows[:-1], rows + rows[:1], [(1, 0, 3, 0, 1)], [(1, 0, 4, 0, float("nan"))]):
            with self.assertRaises(ValueError):
                resident_groups(bad, 1)

    def test_profile(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start,end,text);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,copyKind,srcKind,dstKind,bytes);
            INSERT INTO NVTX_EVENTS VALUES (1,9,'ifn_ep_layer'),(10,20,'ifn_ep_stripe'),(21,30,'ifn_ep_balanced');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2,8,0),(14,18,0),(15,19,1),(24,30,1);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (9,10,0,1,1,2,500),(10,13,0,1,1,2,100),
                (11,14,1,10,1,2,100),(18,19,0,10,2,2,50);
        """)
        result = profile(db, 1)["stripe"]
        self.assertEqual(result["h2d_bytes"], 200)
        self.assertEqual(result["peer_bytes"], 50)
        self.assertEqual(result["kernel_both_s"], 3e-9)
        self.assertEqual(result["upload_both_s"], 2e-9)
        self.assertEqual(result["device_both_s"], 6e-9)
        db.execute("UPDATE NVTX_EVENTS SET text='ifn_ep_staged' WHERE text='ifn_ep_balanced'")
        self.assertEqual(profile(db, 1)["staged"]["windows"], 1)
        db.execute("UPDATE NVTX_EVENTS SET text='ifn_ep_concurrent' WHERE text='ifn_ep_staged'")
        self.assertEqual(profile(db, 1)["concurrent"]["windows"], 1)
        db.execute("INSERT INTO NVTX_EVENTS VALUES (31,40,'ifn_ep_balanced')")
        with self.assertRaisesRegex(ValueError, "Mixed placement"):
            profile(db, 1)
        db.execute("DELETE FROM NVTX_EVENTS WHERE start=31")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (18,21,0)")
        with self.assertRaises(ValueError):
            profile(db, 1)

    def test_checkpoint_receipt(self):
        import inkling2_small_placement_stream as stream

        with tempfile.TemporaryDirectory() as d:
            output = Path(d)/"result"
            verified = Path(d)/"receipt"
            verified.write_text(json.dumps(dict(sha256=stream.PIN["sha256"], files={"shard": 1})))
            args = ["stream", d, str(verified), "binary", "trace", "stripe", "balanced", str(output)]
            def launch(cmd, *, stdout, check):
                self.assertTrue(check)
                stdout.write("partial")
            with (patch.object(sys, "argv", args), patch.object(stream, "layout"),
                  patch.object(stream.subprocess, "run", side_effect=launch) as run,
                  patch.object(stream, "checkpoint_identity") as identity):
                identity.return_value = {"shard": 2}
                with self.assertRaises(ValueError):
                    stream.main()
                run.assert_not_called()
                identity.side_effect = [{"shard": 1}, {"shard": 2}]
                with self.assertRaises(ValueError):
                    stream.main()
                self.assertFalse(output.exists())
                identity.side_effect = None
                identity.return_value = {"shard": 1}
                stream.main()
                self.assertEqual(output.read_text(), "partial")
                output.write_text("original")
                with self.assertRaises(FileExistsError):
                    stream.main()
                self.assertEqual(output.read_text(), "original")

    def test_partial(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"routes"
            path.write_text(json.dumps([0, list(range(8))*1024]))
            capture = windows(path, 1024)
            self.assertEqual(next(capture)[0], 0)
            with self.assertRaises(ValueError):
                next(capture)
            for record in ([1, list(range(8))*1024], [0, [0]*8192], [0, [0]*8]):
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    next(windows(path, 1024))


if __name__ == "__main__":
    unittest.main()
