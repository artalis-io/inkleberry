"""Cross-engine timing accounting on synthetic Nsight rows."""
import sqlite3
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_maya import packed_events, timeline


class Timeline(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,deviceId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,srcKind,dstKind,copyKind,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20,60,0),(40,80,1);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10,30,0,1,2,1,17915904),
                (15,35,1,1,2,10,23307264),(90,100,1,2,2,10,17915904);
        """)

    def test_overlap_with_peer_excludes_peer_transfer(self):
        row = timeline(self.db, (0, 100), packed_events, 1e-7)
        self.assertEqual(row["copies"]["simultaneous_upload_s"], 15e-9)
        self.assertEqual(row["uploads"]["pinned_bytes"], 17915904 + 23307264)
        self.assertEqual(row["uploads"]["exposed_s"], 10e-9)
        self.assertEqual(row["activity"]["copy_only"], 20e-9)
        self.assertEqual(row["kernels"]["simultaneous_s"], 20e-9)

    def test_missing_device_and_timer_drift(self):
        with self.assertRaisesRegex(ValueError, "timer"):
            timeline(self.db, (0, 100), packed_events, 1)
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=1")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            timeline(self.db, (0, 100), packed_events, 1e-7)


if __name__ == "__main__":
    unittest.main()
