#!/usr/bin/env python3
"""Recovery evidence must establish replacement, readiness and complete cleanup."""
import copy
import hashlib
import subprocess
import tempfile
from unittest.mock import patch
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_service import validate_report, verified_release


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

    def test_revision_switch_and_rollback_identity(self):
        self.report['releases']={
            'previous':dict(sums_sha256='a'*64,source={'source_revision':'1'*40}),
            'candidate':dict(sums_sha256='b'*64,source={'source_revision':'2'*40})}
        for event in self.report['events']:
            event['release_sums_sha256']='b'*64 if event['step']=='upgrade' else 'a'*64
        self.assertTrue(validate_report(self.report))
        for index in (0,1,3,4,5,6):
            with self.subTest(step=self.report['events'][index]['step']):
                bad=copy.deepcopy(self.report)
                bad['events'][index]['release_sums_sha256']='c'*64
                with self.assertRaises(ValueError):validate_report(bad)
        bad=copy.deepcopy(self.report)
        del bad['releases']['candidate']['source']
        with self.assertRaises(ValueError):validate_report(bad)

    def test_candidate_itself_must_recover_after_upgrade(self):
        self.report['previous_release_supplied']=True
        with self.assertRaises(ValueError):validate_report(self.report)
        self.report['releases']={
            'previous':dict(sums_sha256='a'*64,source={'source_revision':'1'*40}),
            'candidate':dict(sums_sha256='b'*64,source={'source_revision':'2'*40})}
        for event in self.report['events']:
            event['release_sums_sha256']='b'*64 if event['step']=='upgrade' else 'a'*64
        self.report['events'].insert(5,dict(step='candidate-crash-restart',MainPID='99',
            ActiveState='active',NRestarts='2',http_unready_observed=True,release_sums_sha256='b'*64))
        self.assertTrue(validate_report(self.report))
        bad=copy.deepcopy(self.report);del bad['releases']
        with self.assertRaises(ValueError):validate_report(bad)
        for change in (dict(MainPID='5'),dict(NRestarts='1'),dict(http_unready_observed=False)):
            bad=copy.deepcopy(self.report);bad['events'][5].update(change)
            with self.assertRaises(ValueError):validate_report(bad)

    def test_release_checks_fail_before_service_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            release=Path(tmp)
            (release/'SHA256SUMS').write_text('known checksum inventory\n')
            expected=hashlib.sha256((release/'SHA256SUMS').read_bytes()).hexdigest()
            with patch('qualify_service.subprocess.run') as run:
                with self.assertRaises(RuntimeError):verified_release(release,'0'*64)
                run.assert_not_called()
                self.assertEqual(verified_release(release,expected),release.resolve())
                self.assertEqual(run.call_args.kwargs['cwd'],release.resolve())
                run.side_effect=subprocess.CalledProcessError(1,'sha256sum')
                with self.assertRaises(subprocess.CalledProcessError):verified_release(release,expected)

    def test_previous_release_arguments_are_paired(self):
        script=Path(__file__).resolve().parents[1]/'tools/qualify_service.py'
        required=['--release','/unused','--sums-sha256','0'*64,'--model','/unused',
                  '--tokenizer-sha256','0'*64,'--weights-sha256','0'*64,
                  '--gpu','GPU-unused','--output','/unused']
        for extra in (['--previous-release','/unused'],['--previous-sums-sha256','0'*64]):
            result=subprocess.run([sys.executable,str(script),*required,*extra],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('must be supplied together',result.stderr)


if __name__=='__main__':unittest.main()
