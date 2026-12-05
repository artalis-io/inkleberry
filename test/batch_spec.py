#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from batch_widths import isolation_fixture
from qualify_batch_spec import assess


def fixture(learned=False,long_output=False):
    if long_output:
        from mma_long import fixture as long_fixture
        baseline=long_fixture(2)
    else:baseline=isolation_fixture(2)
    cases=[[0,1],[2,3]] if long_output else [[0,1],[2,3],[4,5],[6,0]]
    cancel_at=1024 if long_output else 4
    expected=[r['tokens'][r['solo_lane']] for r in baseline if r.get('kind')=='profile_trial' and r['capture']]
    rows=[]
    for p,cases in enumerate(cases):
        rows.append(dict(kind='workload',pair=p,cases=cases,physical_width=2))
        schedule=[(1,0,0,-1,True)]+[(2,policy,order,cancel,False)
            for order in range(2) for policy in range(5 if learned else 4) for cancel in (-1,0,1)]
        for temporal,policy,order,cancel,capture in schedule:
            tokens=[t[:cancel_at] if i==cancel else t[:] for i,t in enumerate(expected[p*2:p*2+2])]
            emitted=sum(map(len,tokens))-2
            steps=max(map(len,tokens))-1
            offered=0 if temporal==1 else emitted
            accepted=offered if policy==0 else 0
            rows.append(dict(kind='spec_trial',pair=p,temporal=temporal,proposal=policy,reverse=order,
                             cancel_lane=cancel,capture=capture,steps=steps,offered=offered,accepted=accepted,
                             lookup_hits=0,emitted=emitted,draft_checks=(emitted if capture else offered if policy==4 else 0) if learned else 0,decode_ns=1000000,counts=list(map(len,tokens)),
                             tokens=tokens,**{'pass':True}))
    return rows,baseline


class SpecFrontier(unittest.TestCase):
    def test_complete_replay_is_not_performance_promotion(self):
        rows,baseline=fixture()
        report=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0})
        self.assertEqual(report['native_trials'],100)
        self.assertFalse(report['promotion_ready'])

    def test_mismatch_truncation_wrong_metadata_and_counters_fail(self):
        for key,value in [('temporal',1),('proposal',True),('accepted',999),('capture',0),('steps',0),('pass',False)]:
            rows,baseline=fixture();rows[2][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0})
        for field in ('tokens','counts'):
            rows,baseline=fixture()
            if field=='tokens':rows[2][field][0][-1]=100
            else:rows[2][field][0]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):
                assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0})

    def test_learned_state_observation_is_mandatory(self):
        rows,baseline=fixture(True)
        report=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True)
        self.assertEqual(report['native_trials'],124)
        rows,baseline=fixture(True)
        next(r for r in rows if r.get('proposal')==4)['draft_checks']=0
        with self.assertRaises(ValueError):
            assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True)

    def test_long_outputs_late_cancellation_and_draft_checks(self):
        rows,baseline=fixture(True,True)
        report=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True)
        self.assertEqual(report['native_trials'],62)
        self.assertTrue(report['long_output'])
        self.assertNotIn('Long-output qualification',report['pending'])
        self.assertIn('Reserved-context qualification',report['pending'])
        for change in ('late-token','cancel','draft'):
            broken=copy.deepcopy(rows)
            row=next(r for r in broken if r.get('proposal')==4 and r.get('cancel_lane')==0)
            if change=='late-token':row['tokens'][1][1500]+=1
            elif change=='cancel':row['tokens'][0]=row['tokens'][0][:4];row['counts'][0]=4
            else:row['draft_checks']=0
            with self.subTest(change=change),self.assertRaises(ValueError):
                assess(broken,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True)

    def test_row_policy_cannot_be_substituted_by_old_binary(self):
        rows,baseline=fixture(True,True)
        for r in rows:
            if r.get('kind')=='spec_trial':r['row_attention']=True
        report=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True,True)
        self.assertTrue(report['row_attention'])
        rows[1]['row_attention']=False
        with self.assertRaises(ValueError):
            assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True,True)

    def test_graph_dispatch_and_launches_are_authoritative(self):
        rows,baseline=fixture(True,True)
        for r in rows:
            if r.get('kind')!='spec_trial':continue
            graph=not r['capture']
            r.update(row_attention=True,graphs=graph,graph_captures=0,graph_launches=r['steps'] if graph else 0)
        rows[2]['graph_captures']=1
        report=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True,True,True)
        self.assertTrue(report['speculative_graphs'])
        self.assertNotIn('Speculative graphs and serving',report['pending'])
        self.assertIn('Serving integration',report['pending'])
        for key,value in [('graphs',False),('graph_launches',0),('graph_captures',100000)]:
            bad=copy.deepcopy(rows);bad[2][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                assess(bad,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},True,True,True,True)

    def test_missing_schedule_and_process_failure_fail(self):
        for run in ({'exit_code':1,'source_unchanged':True},{'exit_code':0,'source_unchanged':False}):
            rows,baseline=fixture()
            with self.assertRaises(ValueError):assess(rows,run,baseline,{'exit_code':0})
        rows,baseline=fixture()
        with self.assertRaises(ValueError):assess(rows[:-1],{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0})


if __name__=='__main__':unittest.main()
