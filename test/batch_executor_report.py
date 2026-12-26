#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_batch_executor import assess, assess_provider, assess_incremental, assess_provider_lifecycle, assess_refill, assess_provider_refill, assess_sliced, assess_provider_prefill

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

def refill_fixture(long=False):
    rows,expected=fixture(long)
    for pair in range(2 if long else 4):
        for slot in range(2):
            for stage in range(4):
                tokens=expected[pair*2+(1 if stage==3 else 0)][:]
                if stage in (0,1):tokens=tokens[:1]
                rows.append(dict(pair=pair,scenario=6+slot,member=stage,
                    slot=1-slot if stage==3 else slot,profile=1,
                    status=11 if stage==1 else 0,
                    finish=3 if stage==1 else 1 if tokens[-1]==200006 else 0,tokens=tokens))
    rows.extend([dict(refill=True,active_refills=8 if long else 16),
                 dict(incremental=True,early_retirements=4)])
    return rows,expected

class ExecutorReceipt(unittest.TestCase):
    def test_complete(self):
        for long in (False,True):
            rows,expected=fixture(long)
            result=assess(rows,{'exit_code':0,'source_unchanged':True},expected,long)
            self.assertTrue(result['passed']);self.assertFalse(result['promotion_ready'])
    def test_explicit_mtp_profile_keeps_frozen_tokens(self):
        rows,expected=fixture()
        for row in rows:
            if 'profile' in row:row['profile']=2
        run=dict(exit_code=0,source_unchanged=True)
        self.assertTrue(assess(rows,run,expected,profile=2)['passed'])
        with self.assertRaises(ValueError):assess(rows,run,expected)
        for profile in (True,0,3):
            with self.assertRaises(ValueError):assess(rows,run,expected,profile=profile)
        bad=copy.deepcopy(rows);bad[0]['tokens'][0]=999
        with self.assertRaises(ValueError):assess(bad,run,expected,profile=2)

    def test_provider_mtp_profile_and_tokens(self):
        rows,expected=provider_fixture()
        for row in rows:row['profile']=2
        run=dict(exit_code=0,source_unchanged=True)
        self.assertTrue(assess_provider(rows,run,expected,profile=2)['passed'])
        with self.assertRaises(ValueError):assess_provider(rows,run,expected)
        for profile in (True,0,3):
            with self.assertRaises(ValueError):assess_provider(rows,run,expected,profile=profile)
        bad=copy.deepcopy(rows);bad[0]['tokens'][0]=999
        with self.assertRaises(ValueError):assess_provider(bad,run,expected,profile=2)
        self.assertTrue(assess_provider_lifecycle(rows+[dict(lifecycle=True,early_retirements=2)],
                                                run,expected,profile=2)['passed'])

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
    def test_refill_isolation_and_complete_schedule(self):
        run=dict(exit_code=0,source_unchanged=True)
        for long in (False,True):
            rows,expected=refill_fixture(long)
            self.assertTrue(assess_refill(rows,run,expected,long)['passed'])
            index=next(i for i,r in enumerate(rows) if r.get('scenario')==6)
            for key,value in [('slot',1),('profile',0),('tokens',[999]),('status',11),('finish',2),('member',True)]:
                bad=copy.deepcopy(rows);bad[index][key]=value
                with self.assertRaises(ValueError):assess_refill(bad,run,expected,long)
            for bad in (rows[:-1],rows[:index]+rows[index+1:]):
                with self.assertRaises(ValueError):assess_refill(bad,run,expected,long)
            for count in (0,True,1):
                bad=copy.deepcopy(rows);bad[-2]['active_refills']=count
                with self.assertRaises(ValueError):assess_refill(bad,run,expected,long)

    def test_sliced_schedule_and_partial_cancel(self):
        rows, expected = fixture()
        rows += [dict(prefill_slices=5,prompt_tokens=8192,pair=pair,scenario=scenario,slot=int(scenario==1))
                 for pair in range(4) for scenario in (0,1,4,5)]
        rows += [dict(prefill_cancel=True,pair=3,slot=slot,processed=2048,
                      input_tokens=8192,peer_tokens=expected[7][:]) for slot in (0,1)]
        rows += [dict(incremental=True,early_retirements=4)]
        run=dict(exit_code=0,source_unchanged=True)
        self.assertTrue(assess_sliced(rows,run,expected)['passed'])
        for index,key,value in [(-2,'processed',8192),(-2,'peer_tokens',[999]),
                                 (-2,'slot',0),(44,'prefill_slices',True)]:
            bad=copy.deepcopy(rows);bad[index][key]=value
            with self.assertRaises(ValueError):assess_sliced(bad,run,expected)
        with self.assertRaises(ValueError):assess_sliced(rows[:-3]+rows[-1:],run,expected)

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


def provider_fixture(long=False):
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
    return rows,expected


@unittest.skipIf(sys.platform == "win32", "Native qualification runner is POSIX-only")
class RunnerDispatch(unittest.TestCase):
    def test_native_and_incremental_entrypoints(self):
        # Exercise main and its actual receipt selector without a GPU. Native
        # execution is explicitly doubled; this cannot qualify device behavior.
        import contextlib
        import io
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        import run_batch_executor as runner
        for mode in ('native','incremental','provider','lifecycle','refill','provider-refill','provider-prefill'):
            refill = mode in ('refill','provider-refill')
            incremental = mode == 'incremental'
            provider = mode in ('provider','lifecycle','provider-refill','provider-prefill')
            lifecycle = mode == 'lifecycle' 
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);(root/'docs/validation').mkdir(parents=True)
                frozen={'widths':{'2':{'isolation':{'receipt':{'raw_sha256':'same'}},
                    'manifest':{'checkpoint_sha256':'same','tokenizer_sha256':'same'}}}}
                (root/'docs/validation/mma-scaling-2026-12-03.json').write_text(json.dumps(frozen))
                rows,expected=provider_prefill_fixture() if mode=='provider-prefill' else provider_refill_fixture() if mode=='provider-refill' else provider_fixture() if provider else refill_fixture() if refill else fixture()
                if lifecycle:rows.append({'lifecycle':True,'early_retirements':4})
                if incremental:rows.append({'incremental':True,'early_retirements':4})
                baseline=[{'kind':'profile_trial','capture':True,'solo_lane':0,'tokens':[v]}
                          for v in expected]
                executions=[]
                def execute(command,**kwargs):
                    if command[0]!='make':
                        executions.append(kwargs['env'])
                        kwargs['stdout'].write(''.join(json.dumps(row)+'\n' for row in rows))
                    return SimpleNamespace(returncode=0)
                def open_lock(path, mode):
                    self.assertEqual(path, '/tmp/inference-hillclimb.lock')
                    return (root/'dispatch.lock').open(mode)
                argv=['runner',str(root/'model'),'--gpu','fake','--baseline',str(root/'baseline'),
                      '--out',str(root/'output')]+(['--incremental'] if incremental else [])+(['--provider'] if provider else [])+(['--lifecycle'] if lifecycle else [])+(['--refill'] if refill else [])+(['--sliced-prefill'] if mode=='provider-prefill' else [])
                with mock.patch.multiple(runner,ROOT=root,digest=lambda _: 'same',
                        read_baseline=lambda *_:(baseline,None),gpu_admission=lambda *_:None), \
                     mock.patch.object(sys,'argv',argv), \
                     mock.patch.object(runner.subprocess,'run',side_effect=execute), \
                     mock.patch.object(runner.subprocess,'check_output',return_value='999999'), \
                     mock.patch.dict(os.environ,INKLEBERRY_PROVIDER_REFILL='inherited',INKLEBERRY_BATCH_REFILL='inherited',INKLEBERRY_BATCH_INCREMENTAL='inherited',INKLEBERRY_PROVIDER_LIFECYCLE='inherited'), \
                     mock.patch.object(runner, 'open', create=True, side_effect=open_lock), \
                     contextlib.redirect_stdout(io.StringIO()):
                    runner.main()
                self.assertTrue((root/'dispatch.lock').is_file())
                self.assertEqual(len(executions),1)
                self.assertEqual(executions[0].get('INKLEBERRY_PROVIDER_PREFILL'),'1' if mode=='provider-prefill' else None)
                self.assertEqual(executions[0].get('INKLEBERRY_PROVIDER_REFILL'),'1' if refill and provider else None)
                self.assertEqual(executions[0].get('INKLEBERRY_BATCH_REFILL'),'1' if refill and not provider else None)
                self.assertEqual(executions[0].get('INKLEBERRY_BATCH_INCREMENTAL'),'1' if incremental else None)
                self.assertEqual(executions[0].get('INKLEBERRY_PROVIDER_LIFECYCLE'),'1' if lifecycle else None)
                self.assertTrue(json.loads((root/'output/summary.json').read_text())['passed'])


def provider_refill_fixture(long=False):
    rows,expected=provider_fixture(long)
    native,_=refill_fixture(long)
    for r in native:
        if r.get('scenario',0) in (6,7):
            r=dict(r);r['finish']={0:2,1:1,3:5}[r['finish']];rows.append(r)
    rows.extend([dict(provider_refill=True,active_refills=8 if long else 16),
                 dict(lifecycle=True,early_retirements=4)])
    return rows,expected

def provider_prefill_fixture(long=False):
    rows,expected=provider_fixture(long)
    rows += [dict(provider_prefill=True,slices=4,members=1 if scenario in (2,3) else 2)
             for pair in range(2 if long else 4) for scenario in range(6)]
    rows += [dict(provider_pending_cancel=True,slot=slot,processed=2048,
                  tokens=[expected[-1][:32],expected[-1][:32]]) for slot in (0,1)]
    rows.append(dict(lifecycle=True,early_retirements=4))
    return rows,expected

class ProviderReceipt(unittest.TestCase):
    def test_bounded_provider_schedule(self):
        run=dict(exit_code=0,source_unchanged=True)
        for long in (False,True):
            rows,expected=provider_prefill_fixture(long)
            self.assertTrue(assess_provider_prefill(rows,run,expected,long)['passed'])
            for index,key,value in [(-2,'slot',0),(-2,'processed',0),(-2,'tokens',[[999],[999]]),
                                    (-4,'members',True),(-4,'slices',0)]:
                bad=copy.deepcopy(rows);bad[index][key]=value
                with self.assertRaises(ValueError):assess_provider_prefill(bad,run,expected,long)
            with self.assertRaises(ValueError):assess_provider_prefill(rows[:-3]+rows[-1:],run,expected,long)

    def test_refill_schedule(self):
        run=dict(exit_code=0,source_unchanged=True)
        for long in (False,True):
            rows,expected=provider_refill_fixture(long)
            self.assertTrue(assess_provider_refill(rows,run,expected,long)['passed'])
            index=next(i for i,r in enumerate(rows) if r.get('scenario')==6)
            for key,value in [('slot',1),('profile',0),('tokens',[999]),('status',11),('finish',0),('member',True)]:
                bad=copy.deepcopy(rows);bad[index][key]=value
                with self.assertRaises(ValueError):assess_provider_refill(bad,run,expected,long)
            for bad in (rows[:-1],rows[:index]+rows[index+1:]):
                with self.assertRaises(ValueError):assess_provider_refill(bad,run,expected,long)
            bad=copy.deepcopy(rows);bad[-2]['active_refills']=True
            with self.assertRaises(ValueError):assess_provider_refill(bad,run,expected,long)

    def test_provider_schedule(self):
        for long in (False,True):
            rows,expected = provider_fixture(long)
            run={'exit_code':0,'source_unchanged':True}
            self.assertTrue(assess_provider(rows,run,expected,long)['passed'])
            witness={'lifecycle':True,'early_retirements':4}
            self.assertTrue(assess_provider_lifecycle(rows+[witness],run,expected,long)['passed'])
            for invalid in ({},{'lifecycle':True,'early_retirements':0},
                            {'lifecycle':True,'early_retirements':True}):
                with self.assertRaises(ValueError):assess_provider_lifecycle(rows+[invalid],run,expected,long)
            for field,value in [('member',1),('slot',True),('profile',0),('finish',2),('tokens',[0])]:
                bad=copy.deepcopy(rows);bad[0][field]=value
                with self.assertRaises(ValueError):assess_provider(bad,run,expected,long)
            with self.assertRaises(ValueError):assess_provider(rows[:-1],run,expected,long)
            with self.assertRaises(ValueError):assess_provider(rows,dict(run,exit_code=1),expected,long)

if __name__=='__main__':unittest.main()
