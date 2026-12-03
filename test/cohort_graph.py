#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import copy
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from grouped_moe import timing_fixture
from batch_widths import isolation_fixture
from qualify_grouped_moe import assess_graph
from qualify_mma_throughput import analyze
from qualify_grouped_moe import expert_steps


def fixture(width):
    out=[];pair=None
    for original in timing_fixture(width):
        row=copy.deepcopy(original)
        if row['kind']=='pair':pair=row
        if row['kind']=='moe_dispatch':
            single,group=expert_steps(pair['counts'])
            row.update(expert_grouped=True,row_policy='multiple-active',single_lane_steps=single,grouped_steps=group)
        out.append(row)
        if row['kind']=='moe_dispatch':
            enabled=bool(pair['variant'])
            out.append(dict(kind='cohort_graph',enabled=enabled,captures=int(enabled and pair['repetition']<4),
                            launches=max(pair['counts'])-1 if enabled else 0,cached=4,prepare_ns=100 if enabled else 0))
    return out


class CohortGraphs(unittest.TestCase):
    def test_exact_matched_warm_graphs(self):
        for width in (2,4):
            report=analyze(fixture(width),{'exit_code':0,'monitor_valid':True},queue_width=width,graphs=True)
            self.assertTrue(report['performance_gate_passed'])
            self.assertEqual(report['cold_repetitions_excluded'],[1,2,3])
            self.assertEqual(len(report['candidate_predictions']),7)

    def test_natural_tokens_and_occupancy_against_frozen_reference(self):
        baseline=isolation_fixture(4);rows=[];cached=0
        for original in baseline:
            row=copy.deepcopy(original);rows.append(row)
            if row['kind']=='pair':
                single,group=expert_steps(row['counts'])
                rows.append(dict(kind='moe_dispatch',expert_grouped=True,physical_width=4,
                                 row_policy='multiple-active',single_lane_steps=single,grouped_steps=group))
                cached=min(cached+1,8)
                rows.append(dict(kind='cohort_graph',enabled=True,captures=int(cached<=8 and cached==1),
                                 cached=1,prepare_ns=0,launches=max(row['counts'])-1))
        # One reusable graph is sufficient in this mocked lifecycle fixture.
        first=True
        for row in rows:
            if row['kind']=='cohort_graph':
                row['captures']=int(first);first=False
        run={'exit_code':0,'source_unchanged':True}
        self.assertTrue(assess_graph(rows,run,baseline,{'exit_code':0},4)['frozen_tokens_match'])
        broken=copy.deepcopy(rows)
        next(r for r in broken if r['kind']=='cohort_graph')['launches']=0
        with self.assertRaises(ValueError):assess_graph(broken,run,baseline,{'exit_code':0},4)
        broken=copy.deepcopy(rows)
        next(r for r in broken if r['kind']=='cohort_graph')['cached']=2
        with self.assertRaises(ValueError):assess_graph(broken,run,baseline,{'exit_code':0},4)

    def test_missing_launch_wrong_experts_and_cold_only_fail(self):
        for field,value in [('launches',0),('enabled',False),('captures',True)]:
            rows=fixture(2)
            r=next(r for r in rows if r['kind']=='cohort_graph' and r['enabled'])
            r[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                analyze(rows,{'exit_code':0,'monitor_valid':True},queue_width=2,graphs=True)
        rows=fixture(2)
        for r in rows:
            if r['kind']=='cohort_graph' and r['enabled']:r['captures']=1
        with self.assertRaises(ValueError):
            analyze(rows,{'exit_code':0,'monitor_valid':True},queue_width=2,graphs=True)
        rows=fixture(2)
        next(r for r in rows if r['kind']=='moe_dispatch')['expert_grouped']=False
        with self.assertRaises(ValueError):
            analyze(rows,{'exit_code':0,'monitor_valid':True},queue_width=2,graphs=True)


if __name__=='__main__':unittest.main()
