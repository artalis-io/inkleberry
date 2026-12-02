#!/usr/bin/env python3
"""Recovery evidence must establish replacement, readiness and complete cleanup."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_service import validate_report


class Recovery(unittest.TestCase):
    def setUp(self):
        self.report=dict(passed=True,cleanup_worker_stopped=True,probe_sha256='a'*64,events=[])
        for i,name in enumerate(('initial','crash-restart','bad-checksum-refused','failed-start-rollback','upgrade','rollback','clean-stop-start')):
            self.report['events'].append(dict(step=name,MainPID=str(i+1),ActiveState='active',NRestarts='1',http_unready_observed=i>0))
    def test_complete_recovery_receipt(self):self.assertTrue(validate_report(self.report))
    def test_missing_or_unproven_recovery_is_rejected(self):
        for mutate in (lambda r:r.update(passed=False),lambda r:r.update(cleanup_worker_stopped=False),
            lambda r:r['events'].pop(),lambda r:r['events'][1].update(MainPID='1'),
            lambda r:r['events'][1].update(http_unready_observed=False),lambda r:r['events'][1].update(NRestarts='0'),
            lambda r:r['events'][-1].update(ActiveState='failed'),lambda r:r.update(probe_sha256='')):
            report=copy.deepcopy(self.report);mutate(report)
            with self.assertRaises(ValueError):validate_report(report)


if __name__=='__main__':unittest.main()
