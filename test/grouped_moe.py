#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import copy
import sys
import tempfile
import json
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_grouped_moe import assess,expert_steps
from batch_widths import isolation_fixture,fixture as throughput_fixture
from qualify_mma_throughput import analyze as timing_assess
from run_grouped_moe import read_baseline,execution_env


def fixture(width):
    baseline=isolation_fixture(width);candidate=[]
    for index,row in enumerate(baseline):
        if row['kind']=='pair':
            tokens=baseline[index+1]['tokens']
            mask=sum(1<<i for i,t in enumerate(tokens) if len(t)>1)
            candidate.extend(dict(kind='moe_probe',count=1,visit=v,active_mask=mask,**{'pass':True}) for v in range(48))
        candidate.append(copy.deepcopy(row))
        if row['kind']=='pair':
            single,grouped=expert_steps(row['counts'])
            candidate.append(dict(kind='moe_dispatch',physical_width=width,expert_grouped=True,
                                  row_policy='multiple-active',single_lane_steps=single,grouped_steps=grouped))
    return candidate,baseline


def timing_fixture(width):
    rows=[];pending=None;clock=1000000000
    for source in throughput_fixture(width):
        row=copy.deepcopy(source)
        if row['kind']=='pair':
            row.update(group_level=3,grouped_head=1,execution='phase-reference')
            row['decode_ns']=(980000 if row['variant'] else 1000000)*width
            pending=row
        if row['kind']=='teacher_forced':
            row.update(start_ns=clock,end_ns=clock+pending['decode_ns'])
        if row['kind']=='task_timing':
            row['times']=[[clock-10000]+[clock+i*pending['decode_ns']//6 for i in range(1,7)] for _ in range(width)]
            clock+=pending['decode_ns']+100000
        rows.append(row)
        if row['kind']=='pair':
            single,grouped=expert_steps(row['counts']) if row['variant'] else (0,0)
            rows.append(dict(kind='moe_dispatch',expert_grouped=bool(row['variant']),physical_width=width,
                             row_policy='multiple-active' if row['variant'] else 'per-lane',
                             single_lane_steps=single,grouped_steps=grouped))
    return rows


class GroupedMoE(unittest.TestCase):
    def test_exact_dispatch_policy_for_full_partial_and_solo(self):
        self.assertEqual(expert_steps([96,96,96,38]),(0,95))
        self.assertEqual(expert_steps([96,38]),(58,37))
        self.assertEqual(expert_steps([1,3411,1,1]),(3410,0))
        self.assertEqual(expert_steps([3411,5247,1024,3733]),(1514,3732))

    def test_complete_comparisons_and_frozen_tokens_required(self):
        for width in [2,4]:
            rows,baseline=fixture(width)
            result=assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},width)
            self.assertTrue(result['frozen_tokens_match']);self.assertFalse(result['promotion_ready'])
            self.assertEqual(result['operator_comparisons'],result['pair_trials']*48)

    def test_bit_mismatch_missing_visit_and_wrong_dispatch_fail(self):
        for corrupt in ['mismatch','missing','dispatch','mask','source','occupancy']:
            rows,baseline=fixture(4);run={'exit_code':0,'source_unchanged':True}
            if corrupt=='mismatch':rows[1]['pass']=False
            if corrupt=='missing':rows.pop(1)
            if corrupt=='dispatch':next(r for r in rows if r['kind']=='moe_dispatch')['expert_grouped']=False
            if corrupt=='mask':rows[1]['active_mask']=15
            if corrupt=='source':run['source_unchanged']=False
            if corrupt=='occupancy':next(r for r in rows if r['kind']=='moe_dispatch')['single_lane_steps']+=1
            with self.assertRaises(ValueError):assess(rows,run,baseline,{'exit_code':0},4)

    def test_incremental_moe_timing_is_explicit_and_exact(self):
        run={'exit_code':0,'monitor_valid':True}
        for width in [2,4]:
            result=timing_assess(timing_fixture(width),run,queue_width=width,moe=True)
            self.assertTrue(result['performance_gate_passed'])
            self.assertLess(result['queue_gain']['median'],.10)
            with self.assertRaises(ValueError):timing_assess(timing_fixture(width),run,queue_width=width)
        rows=[r for r in timing_fixture(4) if r['kind']!='moe_dispatch']
        with self.assertRaises(ValueError):timing_assess(rows,run,queue_width=4,moe=True)
        rows=timing_fixture(4);changed=False
        for i,row in enumerate(rows):
            if row['kind']=='queue_predictions' and not changed and rows[i-1]['variant']==1:
                row['tokens'][0][1]=999;rows[i-1]['disagreements'][0]=1;changed=True
        with self.assertRaisesRegex(ValueError,'arithmetic changed predictions'):timing_assess(rows,run,queue_width=4,moe=True)

    def test_long_prompt_and_output_paths_are_explicit(self):
        env=execution_env('GPU-test',Path('/frozen'),Path('/new'),True)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test')
        self.assertEqual(env['INKLEBERRY_TEST_BATCH2_TASK_PROMPTS'],str(Path('/frozen')/'prompts'))
        self.assertEqual(env['INKLEBERRY_TEST_BATCH2_TASK_OUT'],str(Path('/new')))

    def test_preflight_leaves_fresh_baseline_for_final_validator(self):
        rows,baseline=fixture(2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'run-report.json').write_text('{"exit_code":0}')
            (path/'run.jsonl').write_text('\n'.join(json.dumps(r) for r in baseline)+'\n')
            frozen,prior=read_baseline(path,2)
            result=assess(rows,{'exit_code':0,'source_unchanged':True},frozen,prior,2)
            self.assertTrue(result['frozen_tokens_match'])

    def test_stale_worker_profile_and_bad_process_fail(self):
        rows,baseline=fixture(2)
        with self.assertRaises(ValueError):assess(rows,{'exit_code':1,'source_unchanged':True},baseline,{'exit_code':0},2)
        for r in rows:
            if r.get('kind')=='profile_trial':r['profile']='unqualified-profile'
        with self.assertRaises(ValueError):assess(rows,{'exit_code':0,'source_unchanged':True},baseline,{'exit_code':0},2)


if __name__=='__main__':unittest.main()
