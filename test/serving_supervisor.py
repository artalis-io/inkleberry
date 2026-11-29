#!/usr/bin/env python3
"""Bounded shutdown of an unresponsive serving worker and owned descendants."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from process_tree import run
from qualification_safety import alive

PROGRAM = str(Path(sys.argv.pop(1)).resolve())


class Supervisor(unittest.TestCase):
    def test_unresponsive_worker_retains_slot_until_process_fence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'owned.json'
            sentinel = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    run([PROGRAM, '--unresponsive', str(path)], timeout=3)
                self.assertTrue(path.exists(), 'Worker did not reach shutdown barrier')
                pids = json.loads(path.read_text())
                deadline = time.monotonic() + 5
                while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertFalse(any(alive(pid) for pid in pids))
                self.assertIsNone(sentinel.poll(), 'Unrelated process was affected')
            finally:
                sentinel.terminate()
                sentinel.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
