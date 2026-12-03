#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_mma_throughput import analyze
from qualify_batch2 import analyze_mma_profile


def fixture(width):
    queue=[0,1,2,3,4,5,6,0];rows=[];clock=1000000000
    for panel,start in enumerate(range(0,8,width)):
        cases=queue[start:start+width];targets=[[200001,10+c,20+c,30+c,40+c,50+c,200006] for c in cases]
        rows += [dict(kind='workload',pair=panel,physical_width=width,cases=cases),dict(kind='forced_tokens',tokens=targets)]
        for rep in range(11):
            for variant in [0,1,0]:
                ns=(800000 if variant else 1000000)*width
                rows.append(dict(kind='pair',variant=variant,repetition=rep,reverse=rep%2,cancel_lane=-1,counts=[7]*width,
                                 decode_tokens=6*width,decode_ns=ns,group_level=3 if variant else 0,grouped_head=variant,
                                 execution='phase-reference' if variant else 'lane-forward',**{'pass':True}))
                rows.append(dict(kind='teacher_forced',variant=variant,repetition=rep,reverse=rep%2,disagreements=[0]*width,
                                 start_ns=clock,end_ns=clock+ns))
                rows.append(dict(kind='queue_predictions',tokens=targets))
                times=[[clock-10000]+[clock+i*ns//6 for i in range(1,7)] for _ in range(width)]
                rows.append(dict(kind='task_timing',solo_lane=-1,repetition=rep,times=times))
                clock+=ns+100000
    return rows


def isolation_fixture(width):
    queue=[0,1,2,3,4,5,6,0];rows=[]
    for panel,start in enumerate(range(0,8,width)):
        cases=queue[start:start+width];baseline=[[200001,10+c,20+c,30+c,40+c,50+c,200006] for c in cases]
        rows.append(dict(kind='workload',pair=panel,physical_width=width,cases=cases))
        schedule=[(i,True,0,-1,0) for i in range(width)]
        schedule += [(-1,False,i%2,-1,i) for i in range(11)]
        schedule += [(-1,False,i,i,11) for i in range(width)]
        schedule += [(i,False,1,-1,12) for i in range(width)]
        for solo,capture,reverse,cancel,rep in schedule:
            tokens=[b[:1 if solo>=0 and solo!=i else 4 if cancel==i else len(b)] for i,b in enumerate(baseline)]
            rows.append(dict(kind='pair',variant=1,group_level=3,grouped_head=1,reverse=reverse,cancel_lane=cancel,repetition=rep,counts=list(map(len,tokens)),**{'pass':True}))
            profile='grouped-mma-v1-experimental' if width==2 else f'grouped-mma-width{width}-v1-experimental'
            rows.append(dict(kind='profile_trial',profile=profile,physical_width=width,group_level=3,solo_lane=solo,capture=capture,
                             reverse=reverse,cancel_lane=cancel,repetition=rep,tokens=tokens,**{'pass':True}))
            rows.append(dict(kind='task_timing',solo_lane=solo,repetition=rep,times=[[1000000+1000*i for i in range(len(t))] for t in tokens]))
    return rows


class Widths(unittest.TestCase):
    def test_all_lanes_masks_and_solo_recovery_required(self):
        for width in [2,4,8]:
            rows=isolation_fixture(width)
            result=analyze_mma_profile(rows,{'exit_code':0},queue_width=width)
            self.assertEqual(result['solo_baselines'],8);self.assertEqual(result['legacy_replays'],8)
            self.assertEqual(result['pair_trials'],(11+3*width)*(8//width))
            rows=isolation_fixture(width)
            target=next(r for r in rows if r['kind']=='profile_trial' and not r['capture'] and r['solo_lane']==-1)
            target['tokens'][-1][1]=999
            with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},queue_width=width)

    def test_same_queue_and_work_at_every_width(self):
        for width in [2,4,8]:
            r=analyze(fixture(width),{'exit_code':0,'monitor_valid':True},queue_width=width)
            self.assertEqual(r['decode_steps'],48);self.assertEqual(len(r['targets']),8)
            self.assertEqual(len(r['per_request_latency']),80)
            self.assertTrue(r['performance_gate_passed']);self.assertFalse(r['promotion_ready'])

    def test_wrong_width_missing_timing_and_predictions_rejected(self):
        with self.assertRaises(ValueError):analyze(fixture(4),{'exit_code':0,'monitor_valid':True},queue_width=8)
        for kind in ['task_timing','queue_predictions']:
            rows=[r for r in fixture(8) if r['kind']!=kind]
            with self.assertRaises(ValueError):analyze(rows,{'exit_code':0,'monitor_valid':True},queue_width=8)
        rows=fixture(4);next(r for r in rows if r['kind']=='teacher_forced')['disagreements'][0]=1
        with self.assertRaises(ValueError):analyze(rows,{'exit_code':0,'monitor_valid':True},queue_width=4)


if __name__=='__main__':unittest.main()
