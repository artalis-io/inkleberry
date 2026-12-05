#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_batch_spec_timing import analyze


def fixture():
    rows=[];base=[];clock=1000000000
    for p,cases in enumerate([[0,1],[2,3],[4,5],[6,0]]):
        rows.append(dict(kind='workload',cases=cases));tokens=[[1,2,3,200006],[4,5,6,200006]]
        base.extend(tokens)
        rows.append(dict(kind='spec_trial',capture=True,round=-1,tokens=tokens,**{'pass':True}))
        for rep in range(7):
            for slot in range(3):
                ns=900000 if slot==1 else 1000000
                rows.append(dict(kind='spec_trial',round=rep,slot=slot,reverse=rep%2,cancel_lane=-1,
                    capture=False,temporal=2 if slot==1 else 1,proposal=4 if slot==1 else 0,tokens=copy.deepcopy(tokens),
                    emitted=6,decode_ns=ns,draft_checks=4 if slot==1 else 0,offered=4 if slot==1 else 0,
                    accepted=2 if slot==1 else 0,times=[[clock+i*100000 for i in range(4)] for _ in range(2)],**{'pass':True}))
                clock+=ns+1000000
    return rows,{'natural_output_sha256':[hashlib.sha256(json.dumps(t).encode()).hexdigest() for t in base]}


def graph_fixture():
    rows,frozen=fixture();panels=[]
    for r in rows:
        if r['kind']=='workload':panels.append([])
        panels[-1].append(r)
    out=[]
    for panel in panels:
        panel=copy.deepcopy(panel)
        extra=copy.deepcopy(panel[-3:])
        for r in extra:r.update(round=7,reverse=1)
        panel.extend(extra)
        for r in panel:
            if r.get('kind')!='spec_trial':continue
            r.update(row_attention=True,graphs=False,graph_captures=0,graph_launches=0)
            if r.get('capture'):continue
            graph=r['slot']==1
            r.update(temporal=2,proposal=4,draft_checks=4,offered=4,accepted=2,steps=3,
                     graphs=graph,graph_launches=3 if graph else 0,
                     graph_captures=1 if graph and r['round']<2 else 0)
        out.extend(panel)
    return out,frozen


class Timing(unittest.TestCase):
    def test_long_corpus_hashes_and_missing_panel_fail_closed(self):
        rows,frozen=fixture()
        rows=rows[:46]
        refs=[r for r in rows if r.get('capture')]
        long_frozen={'natural_mma_tokens_sha256':{str(i):hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest() for i,t in enumerate(t for r in refs for t in r['tokens'])}}
        result=analyze(rows,{'exit_code':0,'monitor_valid':True},long_frozen,True)
        self.assertTrue(result['long_output'])
        long_frozen['natural_mma_tokens_sha256']['3']='wrong'
        with self.assertRaises(ValueError):analyze(rows,{'exit_code':0,'monitor_valid':True},long_frozen,True)
        with self.assertRaises(ValueError):analyze(rows[:-1],{'exit_code':0,'monitor_valid':True},frozen,True)

    def test_row_policy_receipts_are_explicit(self):
        rows,frozen=fixture()
        for r in rows:
            if r.get('kind')=='spec_trial':r['row_attention']=True
        report=analyze(rows,{'exit_code':0,'monitor_valid':True},frozen,row_attention=True)
        self.assertTrue(report['row_attention'])
        rows[1]['row_attention']=False
        with self.assertRaises(ValueError):analyze(rows,{'exit_code':0,'monitor_valid':True},frozen,row_attention=True)

    def test_graph_timings_warm_both_orders_and_reject_cold_or_fake_runs(self):
        rows,frozen=graph_fixture()
        report=analyze(rows,{'exit_code':0,'monitor_valid':True},frozen,row_attention=True,spec_graphs=True)
        self.assertTrue(report['speculative_graphs'])
        self.assertTrue(report['performance_gate_passed'])
        index=next(i for i,r in enumerate(rows) if r.get('round')==2 and r.get('slot')==1)
        for key,value in [('graph_captures',1),('graph_launches',0),('graphs',False),('proposal',0),('temporal',1)]:
            bad=copy.deepcopy(rows);bad[index][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                analyze(bad,{'exit_code':0,'monitor_valid':True},frozen,row_attention=True,spec_graphs=True)
        with self.assertRaises(ValueError):analyze(rows[:-1],{'exit_code':0,'monitor_valid':True},frozen,row_attention=True,spec_graphs=True)

    def test_matched_benefit_is_not_serving_promotion(self):
        rows,frozen=fixture();x=analyze(rows,{'exit_code':0,'monitor_valid':True},frozen)
        self.assertTrue(x['performance_gate_passed']);self.assertFalse(x['promotion_ready'])
        self.assertAlmostEqual(x['queue_gain']['median'],1/9)

    def test_unmatched_outputs_drafts_schedule_and_monitor_fail(self):
        for key,value in [('slot',0),('draft_checks',0),('temporal',1),('round',5),('pass',False)]:
            rows,frozen=fixture();rows[3][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                analyze(rows,{'exit_code':0,'monitor_valid':True},frozen)
        rows,frozen=fixture()
        with self.assertRaises(ValueError):analyze(rows,{'exit_code':0,'monitor_valid':False},frozen)
        with self.assertRaises(ValueError):analyze(rows[:-1],{'exit_code':0,'monitor_valid':True},frozen)


if __name__=='__main__':unittest.main()
