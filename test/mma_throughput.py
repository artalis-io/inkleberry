#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_mma_throughput import analyze
import nvml_batch_monitor as monitor


def fixture():
    rows=[];clock=1000000
    for panel in range(3):
        rows.append(dict(kind='workload',pair=panel,cases=[[0,2],[3,5],[4,6]][panel]))
        rows.append(dict(kind='forced_tokens',tokens=[[1,2,3,200006],[4,5,6,7,200006]]))
        for rep in range(11):
            for variant in [0,1,0]:
                ns=8000 if variant else 10000
                rows.append(dict(kind='pair',variant=variant,repetition=rep,reverse=rep%2,cancel_lane=-1,
                                 counts=[4,5],decode_tokens=7,decode_ns=ns,group_level=3 if variant else 0,
                                 grouped_head=variant,execution='phase-reference' if variant else 'lane-forward',**{'pass':True}))
                rows.append(dict(kind='teacher_forced',variant=variant,repetition=rep,reverse=rep%2,
                                 disagreements=[1,1] if variant else [0,0],start_ns=clock,end_ns=clock+ns))
                clock+=ns+1000
    return rows


class Throughput(unittest.TestCase):
    def test_matched_benefit_is_not_model_promotion(self):
        report=analyze(fixture(),{'exit_code':0,'monitor_valid':True})
        self.assertTrue(report['performance_gate_passed']);self.assertFalse(report['promotion_ready'])
        self.assertEqual(report['panels'][0]['paired_gain']['median'],.25)

    def test_invalid_monitor_and_process_are_rejected(self):
        for r in [{'exit_code':1,'monitor_valid':True},{'exit_code':0,'monitor_valid':False}]:
            with self.assertRaises(ValueError):analyze(fixture(),r)

    def test_unmatched_work_dispatch_control_or_timing_rejected(self):
        for index,key,value in [(2,'decode_tokens',8),(2,'variant',False),(2,'grouped_head',1),(3,'disagreements',[1,0]),
                                (3,'end_ns',1000001),(6,'counts',[4,6]),(7,'start_ns',1)]:
            rows=fixture();rows[index][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                analyze(rows,{'exit_code':0,'monitor_valid':True})
        with self.assertRaises(ValueError):analyze(fixture()[:-1],{'exit_code':0,'monitor_valid':True})

    def test_resident_memory_is_not_compute_activity(self):
        idle=dict(pid=20,smUtil=0,memUtil=0,encUtil=0,decUtil=0)
        own=dict(idle,pid=10,smUtil=100)
        self.assertEqual(monitor.foreign_activity([idle,own],10),[])
        active=dict(idle,memUtil=1)
        self.assertEqual(monitor.foreign_activity([active,own],10),[active])

    def test_unsupported_sampling_fails_closed_and_shuts_down(self):
        lib=SimpleNamespace(nvmlInit_v2=Mock(return_value=0),nvmlDeviceGetHandleByUUID=Mock(return_value=0),
                            nvmlDeviceGetProcessUtilization=Mock(return_value=3),nvmlShutdown=Mock(return_value=0))
        with patch.object(monitor.c,'CDLL',return_value=lib),self.assertRaises(RuntimeError):
            monitor.Monitor('GPU-test')
        lib.nvmlShutdown.assert_called_once()


if __name__=='__main__':
    unittest.main()
