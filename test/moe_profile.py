#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from analyze_moe_profile import occupancy,capture,validate_native,frozen_tokens,validate_counts,validate_shapes,STARTS
from mma_long import fixture


def routes():
    return [dict(kind='moe_occupancy',step=s+i,active_mask=15 if window<3 else 2,
                 visits=[([112,8,4,0,4] if window<3 else [120,8,0,0,0]) for _ in range(48)])
            for window,s in enumerate(STARTS) for i in range(8)]


def native():
    return fixture(4)[:1+5*3]


class MoEProfile(unittest.TestCase):
    def test_occupancy_distribution_and_tail(self):
        windows=occupancy(routes())
        self.assertEqual(windows[0]['selection_redundancy_percent'],50)
        self.assertEqual(windows[0]['selected_expert_occupancy_percent'],{'1':50,'2':25,'3':0,'4':25})
        self.assertEqual(windows[3]['selection_redundancy_percent'],0)
        for mutate in ('counts','mask','steps'):
            rows=routes()
            if mutate=='counts':rows[0]['visits'][0][0]+=1
            if mutate=='mask':rows[-1]['active_mask']=15
            if mutate=='steps':rows.pop()
            with self.assertRaises(ValueError):occupancy(rows)

    def test_failed_or_changed_frozen_outputs_rejected(self):
        report=dict(exit_code=0,frozen_outputs_match=True,source_unchanged=True)
        self.assertTrue(validate_native(native(),report)['passed'])
        for field,value in [('exit_code',1),('frozen_outputs_match',False),('source_unchanged',False)]:
            with self.assertRaises(ValueError):validate_native(native(),dict(report,**{field:value}))
        self.assertTrue(frozen_tokens(native(),fixture(4)))
        changed=native();changed[2]['tokens'][0][1800]=999
        with self.assertRaises(ValueError):frozen_tokens(changed,fixture(4))
        rows=native();rows[-2]['tokens'][0][1800]=999
        with self.assertRaises(ValueError):validate_native(rows,report)
        with self.assertRaises(ValueError):validate_native(native()[:-1],report)

    def test_truncated_sqlite_window_rejected(self):
        validate_counts({'moe_projection_kernels':3072,'router_kernels':3072},15)
        validate_counts({'moe_projection_kernels':768,'router_kernels':768},2)
        validate_counts({'moe_projection_kernels':768,'router_kernels':768},15,grouped=True)
        with self.assertRaises(ValueError):validate_counts({'moe_projection_kernels':3072,'router_kernels':3072},15,grouped=True)
        for field in ('moe_projection_kernels','router_kernels'):
            record={'moe_projection_kernels':3072,'router_kernels':3072};record[field]-=1
            with self.assertRaises(ValueError):validate_counts(record,15)

    def test_actual_launch_rows_enforce_single_lane_tail(self):
        def result(rows):return {'expert_launch_shapes':[{'family':'MoE up','grid':[144,8*rows,1],'calls':384}]}
        validate_shapes(result(4),15,True)
        validate_shapes(result(1),2,True)
        with self.assertRaises(ValueError):validate_shapes(result(4),2,True)
        with self.assertRaises(ValueError):validate_shapes(result(1),15,True)

    def test_projection_union_and_exclusive_wall_not_sum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'capture.sqlite'
            db=sqlite3.connect(path)
            db.executescript('''
CREATE TABLE StringIds(id INTEGER,value TEXT);
INSERT INTO StringIds VALUES(1,'ifn_cuda_moe_up'),(2,'other'),(3,'ifn_cuda_moe_down'),(4,'cudaLaunchKernelExC_v11060');
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,gridX INTEGER,gridY INTEGER,gridZ INTEGER,blockX INTEGER,blockY INTEGER,blockZ INTEGER);
INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,10,1,144,8,1,128,1,1),(5,15,2,1,1,1,32,1,1),(15,20,3,144,1,1,576,1,1);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER);
INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(0,2,4);
CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,bytes INTEGER,copyKind INTEGER);
INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1,3,640,8);
CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id INTEGER,label TEXT);
INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(8,'Device-to-Device');
''');db.commit();db.close()
            connections=[];original_connect=sqlite3.connect
            def tracked_connect(*args,**kwargs):
                connection=original_connect(*args,**kwargs);connections.append(connection);return connection
            try:
                with patch('sqlite3.connect',side_effect=tracked_connect):r=capture(path)
                self.assertEqual(len(connections),2)
                for connection in connections:
                    with self.assertRaises(sqlite3.ProgrammingError):connection.execute('select 1')
            finally:
                for connection in connections:connection.close()
            self.assertEqual(r['moe_projection_union_ns'],15)
            self.assertEqual(r['moe_projection_union_wall_percent'],75)
            self.assertEqual(r['moe_projection_exclusive_ns'],10)
            self.assertIsNone(r['candidate_expert_packing_scatter_ns'])
            self.assertEqual(r['cpu_api_groups']['launch'],{'calls':1,'sum_ns':2,'union_ns':2})
            self.assertEqual(r['copies_by_kind']['Device-to-Device']['bytes'],640)


if __name__=='__main__':unittest.main()
