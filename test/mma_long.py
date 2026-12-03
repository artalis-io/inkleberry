#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_mma_long import answer,score,assess,NUMBERS,ROWS,EXTRACT,CODE
from qualify_batch2 import analyze_mma_profile
from batch_widths import isolation_fixture


def fixture(width):
    rows=[];panel=-1;skip=False
    for source in isolation_fixture(width):
        row=copy.deepcopy(source)
        if row['kind']=='workload':
            panel+=1
            if panel>=4//width:break
            row['cases']=list(range(panel*width,(panel+1)*width))
        if row['kind']=='pair':skip=row['repetition'] in range(3,11)
        if skip:continue
        def tokens(i):
            solo=row.get('solo_lane',-1);cancel=row.get('cancel_lane',-1)
            n=1 if solo>=0 and solo!=i else 1024 if cancel==i else 2050
            return ([200001]+[10+i]*2048+[200006])[:n]
        if row['kind']=='profile_trial':
            row['tokens']=[tokens(i) for i in range(width)]
            rows[-1]['counts']=list(map(len,row['tokens']))
        if row['kind']=='task_timing':
            row['times']=[[1000000+1000*i for i in range(len(t))] for t in rows[-1]['tokens']]
        rows.append(row)
    return rows


class LongOutput(unittest.TestCase):
    def test_strict_long_eos_and_framing(self):
        meta=dict(semantic_version=1,finish_reason=1,generated_tokens=3000,max_output_tokens=8192)
        raw='<|message_model|><|content_text|>okay<|end_message|><|content_model_end_sampling|>'
        self.assertEqual(answer(raw,meta),'okay')
        for field,value in [('generated_tokens',200),('generated_tokens',8192),('finish_reason',2),('max_output_tokens',2048),('semantic_version',True)]:
            with self.assertRaises(ValueError):answer(raw,dict(meta,**{field:value}))
        with self.assertRaises(ValueError):answer(raw.replace('<|end_message|>',''),meta)

    def test_exact_oracles_detect_corruption_and_wrong_types(self):
        score('json',json.dumps(NUMBERS),'unused')
        score('copy','\n'.join(ROWS),'unused');score('extraction','\n'.join(EXTRACT),'unused')
        for case,text in [('json',json.dumps(NUMBERS[:-1])),('json',json.dumps([True]+NUMBERS[1:])),
                          ('copy','\n'.join(ROWS[::-1])),('extraction','\n'.join(EXTRACT[:-1]))]:
            with self.assertRaises(ValueError):score(case,text,'unused')
        with patch('run_mma_long.compile_and_test') as compile_test:
            score('code',CODE,'sandbox');compile_test.assert_called_once()
            with self.assertRaises(ValueError):score('code',CODE.replace('return 668;','return 669;'),'sandbox')

    def test_long_baselines_masks_lane_positions_and_recovery(self):
        for width in [2,4]:
            rows=fixture(width)
            report=analyze_mma_profile(rows,{'exit_code':0},long_width=width)
            self.assertEqual(report['pair_trials'],(3+3*width)*(4//width))
            self.assertEqual(report['legacy_replays'],4)
            r=next(r for r in rows if r['kind']=='profile_trial' and r['cancel_lane']==width-1)
            r['tokens'][0][1500]=999
            with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},long_width=width)
            with self.assertRaises(ValueError):analyze_mma_profile(fixture(width),{'exit_code':1},long_width=width)

    def test_source_drift_cannot_pass_even_with_good_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'run.jsonl').write_text('')
            raw='<|message_model|><|content_text|>'+json.dumps(NUMBERS)+'<|end_message|><|content_model_end_sampling|>'
            meta=dict(semantic_version=1,finish_reason=1,generated_tokens=3000,max_output_tokens=8192,
                      times=list(range(1,3001)))
            for profile in ['legacy','mma']:
                (out/f'{profile}-0-0.txt').write_text(raw)
                (out/f'{profile}-0-0.json').write_text(json.dumps(meta))
            with patch('run_mma_long.CASES',[('json','prompt')]),patch('run_mma_long.analyze_mma_profile',return_value={'passed':True}):
                self.assertFalse(assess(out,2,'unused',{'exit_code':0,'source_unchanged':False})['passed'])
                self.assertTrue(assess(out,2,'unused',{'exit_code':0,'source_unchanged':True})['passed'])

    def test_missing_late_timelines_and_short_receipts_rejected(self):
        rows=fixture(4);rows.pop()
        with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},long_width=4)
        rows=fixture(2)
        r=next(r for r in rows if r['kind']=='profile_trial');r['tokens'][0][-1]=100
        with self.assertRaises(ValueError):analyze_mma_profile(rows,{'exit_code':0},long_width=2)


if __name__=='__main__':unittest.main()
