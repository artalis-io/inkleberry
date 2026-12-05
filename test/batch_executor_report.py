#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_batch_executor import assess, assess_provider, assess_incremental

def fixture(long=False):
    pairs=2 if long else 4;expected=[[i+1]* (1100 if long else 7)+[200006] for i in range(pairs*2)]
    rows=[]
    for pair in range(pairs):
        for scenario in range(6):
            for member in range(1 if scenario in (2,3) else 2):
                cancel=scenario==4+member
                rows.append(dict(pair=pair,scenario=scenario,member=member,
                                 slot=1-member if scenario==1 else 1 if scenario==3 else member,
                                 profile=1,status=11 if cancel else 0,finish=3 if cancel else 1,
                                 tokens=expected[pair*2+member][:1024 if long else 4] if cancel else expected[pair*2+member][:]))
        rows.append(dict(pair=pair,singleton_replay=True,tokens=20))
    return rows,expected

class ExecutorReceipt(unittest.TestCase):
    def test_complete(self):
        for long in (False,True):
            rows,expected=fixture(long)
            result=assess(rows,{'exit_code':0,'source_unchanged':True},expected,long)
            self.assertTrue(result['passed']);self.assertFalse(result['promotion_ready'])
    def test_incremental_retirement(self):
        rows,expected=fixture()
        run={'exit_code':0,'source_unchanged':True}
        witness={'incremental':True,'early_retirements':4}
        self.assertTrue(assess_incremental(rows+[witness],run,expected)['passed'])
        for invalid in ({},{'incremental':True,'early_retirements':0},
                        {'incremental':True,'early_retirements':True},
                        {'incremental':False,'early_retirements':4}):
            with self.assertRaises(ValueError):assess_incremental(rows+[invalid],run,expected)
        with self.assertRaises(ValueError):assess_incremental(rows,run,expected)
    def test_substitution_and_incomplete_schedule(self):
        rows,expected=fixture()
        for key,value in [('profile',0),('slot',1),('status',11),('finish',3),('tokens',[0]),('pair',True)]:
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                assess(bad,{'exit_code':0,'source_unchanged':True},expected)
        for bad in (rows[:-1],rows[1:]):
            with self.assertRaises(ValueError):assess(bad,{'exit_code':0,'source_unchanged':True},expected)
        bad=copy.deepcopy(rows);bad[0]['tokens'][0]=True
        with self.assertRaises(ValueError):assess(bad,{'exit_code':0,'source_unchanged':True},expected)
    def test_failed_or_changed_native_run(self):
        rows,expected=fixture()
        for run in ({'exit_code':1,'source_unchanged':True},{'exit_code':0,'source_unchanged':False},
                    {'exit_code':False,'source_unchanged':True}):
            with self.assertRaises(ValueError):assess(rows,run,expected)


class ProviderReceipt(unittest.TestCase):
    def test_provider_schedule(self):
        for long in (False,True):
            native, expected = fixture(long)
            rows=[]
            for row in native:
                if 'scenario' not in row: continue
                row=dict(row)
                if row['scenario']==1:
                    row['member'],row['slot']=1-row['member'],row['member']
                    row['tokens']=expected[row['pair']*2+row['member']][:]
                elif row['scenario']==3:
                    row['member']=1;row['slot']=0
                    row['tokens']=expected[row['pair']*2+1][:]
                row['finish']=5 if row['status']==11 else 1
                rows.append(row)
            run={'exit_code':0,'source_unchanged':True}
            self.assertTrue(assess_provider(rows,run,expected,long)['passed'])
            for field,value in [('member',1),('slot',True),('profile',0),('finish',2),('tokens',[0])]:
                bad=copy.deepcopy(rows);bad[0][field]=value
                with self.assertRaises(ValueError):assess_provider(bad,run,expected,long)
            with self.assertRaises(ValueError):assess_provider(rows[:-1],run,expected,long)
            with self.assertRaises(ValueError):assess_provider(rows,dict(run,exit_code=1),expected,long)

if __name__=='__main__':unittest.main()
