#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import run_batch2


class ExperimentRunner(unittest.TestCase):
    def test_build_failure_never_runs_stale_binary(self):
        for mode, target in [('grouped-qkv', '.build/batch2-native'),
                             ('grouped-exact', '.build/batch2-exact-native')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                with patch.object(run_batch2.subprocess, 'run', side_effect=subprocess.CalledProcessError(2, ['make'])) as run:
                    with self.assertRaises(subprocess.CalledProcessError):
                        run_batch2.run_campaign(Path('unused'), 'GPU-unused', mode, Path(tmp) / 'out')
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.args[0][0], 'make')
                    self.assertIn(target, run.call_args.args[0])
                    self.assertTrue(run.call_args.kwargs['check'])

    def test_mode_mismatch_is_not_qualification(self):
        run_batch2.verify_mode([{'kind': 'pair', 'variant': 1, 'group_level': 4}], 4)
        for records in [[], [{'kind': 'pair', 'variant': 1, 'group_level': 3}],
                        [{'kind': 'pair', 'variant': 0, 'group_level': 4}]]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                run_batch2.verify_mode(records, 4)

    def test_shared_admission_cannot_qualify_performance(self):
        snapshot = 'GPU-test, 100\nGPU-test, 101\nGPU-other, 999\n'
        self.assertEqual(run_batch2.gpu_admission(snapshot, 'GPU-test', 'mma-profile', [100,101], 42000), [100,101])
        for mode,pids,free in [('mma-profile',[],42000), ('grouped-all',[100,101],42000),
                               ('mma-profile',[100],42000), ('mma-profile',[100,101],32000),
                               ('mma-profile',[100,101],None)]:
            with self.subTest(mode=mode,pids=pids,free=free), self.assertRaises(ValueError):
                run_batch2.gpu_admission(snapshot,'GPU-test',mode,pids,free)
        self.assertEqual(run_batch2.gpu_admission('', 'GPU-test', 'grouped-all'), [])

    def test_existing_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'; out.mkdir()
            (out / 'keep').write_text('preserve')
            with patch.object(run_batch2.subprocess, 'run') as run:
                with self.assertRaises(FileExistsError):
                    run_batch2.run_campaign(Path('unused'), 'GPU-unused', 'grouped-qkv', out)
                run.assert_not_called()
            self.assertEqual((out / 'keep').read_text(), 'preserve')


if __name__ == '__main__':
    unittest.main()
