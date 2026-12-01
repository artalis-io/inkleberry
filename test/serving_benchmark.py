#!/usr/bin/env python3
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_serving import native_grade,quality

class Benchmark(unittest.TestCase):
    def rows(self):
        return [dict(case=c,run=r,workload_revision='native-serving-v1',profile='fixed',warmup=r==0,
                     generated=2,tokens=[1,2],first_token_ns=10,elapsed_ns=20,accepted=1,drafts=4,steps=1,
                     input_sha256=str(c),config_sha256='config') for c in range(7) for r in range(6)]
    def test_complete_repetitions(self):self.assertEqual(len(native_grade(self.rows(),'fixed')),42)
    def test_invalid_or_incomplete_repetitions(self):
        rows=self.rows()
        for bad in [rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]]]:
            with self.assertRaises(ValueError):native_grade(bad,'fixed')
    def test_timing_usage_acceptance_and_profile_fail_closed(self):
        for key,value in [('generated',3),('accepted',5),('first_token_ns',0),('elapsed_ns',1),('profile','ar'),('warmup',True)]:
            rows=self.rows();rows[1][key]=value
            with self.assertRaises(ValueError):native_grade(rows,'fixed')
    def test_mutated_input_or_configuration_rejected(self):
        for key in ['input_sha256','config_sha256']:
            rows=self.rows();rows[2][key]='changed'
            with self.assertRaises(ValueError):native_grade(rows,'fixed')
    def test_ar_cannot_report_speculation(self):
        rows=self.rows()
        for r in rows:r.update(profile='ar')
        with self.assertRaises(ValueError):native_grade(rows,'ar')
        for r in rows:r.update(drafts=0,accepted=0,steps=0)
        native_grade(rows,'ar')
    def test_quality_does_not_hide_truncation_or_wrong_answers(self):
        self.assertFalse(all(quality('arithmetic',{'content':'18'},'stop').values()))
        self.assertFalse(all(quality('arithmetic',{'content':'17'},'length').values()))
        self.assertTrue(all(quality('extraction',{'content':'{"name":"Acme","quantity":17}'},'stop').values()))
        self.assertFalse(all(quality('code-edit',{'content':'def add(x, items=[]): pass'},'stop').values()))
if __name__=='__main__':unittest.main()
