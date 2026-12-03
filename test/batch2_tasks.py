#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_batch2_tasks import score, latency
from semantic_acceptance import final_answer
from qualify_batch2 import analyze_mma_profile
from batch2_mma_profile import fixture as old_fixture


def task_fixture():
    source=old_fixture();panels=[]
    for r in source:
        if r['kind']=='workload':panels.append([])
        panels[-1].append(r)
    panels.append(copy.deepcopy(panels[0]));out=[]
    for panel,rows in enumerate(panels):
        rows[0]['pair']=panel;rows[0]['cases']=[[0,1],[2,3],[4,5],[6,0]][panel]
        keep=[];i=0
        while i<len(rows):
            r=rows[i]
            if r['kind']=='pair' and r['cancel_lane']==-1 and 3<=r['repetition']<11:
                i+=2;continue
            keep.append(r)
            if r['kind']=='profile_trial':
                times=[[1000000000+j*5000000 for j in range(len(t))] for t in r['tokens']]
                keep.append(dict(kind='task_timing',solo_lane=r['solo_lane'],repetition=r['repetition'],times=times))
            i+=1
        out.extend(keep)
    return out


class TaskQuality(unittest.TestCase):
    def test_exact_oracles_and_strict_json(self):
        for case,answer in [('arithmetic','2605'),('negative','-159'),('copy','Rk9-582_mQ'),('retrieval','TALON-4826'),
                            ('json','{"name":"Raven","quantity":23,"urgent":true}')]:
            score(case,answer,'unused')
            with self.subTest(case=case),self.assertRaises(ValueError):score(case,answer+' wrong','unused')
        with self.assertRaises(ValueError):score('json','{"name":"Raven","quantity":23,"urgent":1}','unused')

    def test_incomplete_output_is_not_quality_success(self):
        meta=dict(semantic_version=1,finish_reason=0,max_output_tokens=2048,generated_tokens=2048)
        with self.assertRaises(ValueError):final_answer('<|message_model|><|content_text|>2605',meta)

    def test_latency_and_invalid_timelines(self):
        r=latency([1000000,5000000,11000000,19000000],[2000000,6000000,10000000])
        self.assertEqual(r['first_gap_ms'],4);self.assertEqual(r['p50_ms'],6)
        self.assertEqual(r['solo_tail']['p50_ms'],8)
        for values in [[],[0],[1,1],[2,1]]:
            with self.assertRaises(ValueError):latency(values)

    def test_task_coverage_and_timing_are_required(self):
        r=analyze_mma_profile(task_fixture(),{'exit_code':0},tasks=True)
        self.assertEqual(r['pair_trials'],36);self.assertFalse(r['promotion_ready'])
        rows=task_fixture();rows=[r for r in rows if r['kind']!='task_timing']
        with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},tasks=True)
        rows=task_fixture();next(r for r in rows if r['kind']=='task_timing')['times'][0]=[1]
        with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},tasks=True)


if __name__=='__main__':unittest.main()
