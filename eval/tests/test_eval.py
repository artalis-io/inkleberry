"""Scorer and evidence adversaries. These tests never run a real model."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from corpus import freeze,generate,code_value,sha
from run import jobs,read_split,receipts,assess
from score import score,strict_equal
from settings import load as profile_load


def receipt(text='42'):
    return dict(kind='result',id='assessment-one',status=0,finish=1,input_tokens=25,generated_tokens=3,
                reused_tokens=0,utf8_replacements=0,overflow=False,run_ns=100,ttft_ns=50,
                rss_peak_bytes=1024,content=text,reasoning='')


class Quality(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.profile,self.profile_hash=profile_load()
        self.task=dict(version=1,id='assessment-one',category='arithmetic',kind='exact',prompt='What is six times seven?',expected='42')

    def test_reproducible_balanced_unseen_splits(self):
        a=generate('unit-seed','assessment',100);b=generate('unit-seed','reserve',25)
        self.assertEqual(a,generate('unit-seed','assessment',100))
        self.assertNotEqual(a,generate('other-seed','assessment',100))
        self.assertFalse({x['id'] for x in a}&{x['id'] for x in b})
        self.assertEqual({c:sum(t['category']==c for t in a) for c in {t['category'] for t in a}},
                         {c:20 for c in ('arithmetic','json','code','retrieval','instructions')})

    def test_frozen_corpus_rejects_changes_and_reserve_is_sealed(self):
        directory=self.root/'corpus';freeze(directory,'unit-seed')
        tasks,manifest=read_split(directory,'assessment');self.assertEqual(len(tasks),100)
        with self.assertRaises(ValueError):read_split(directory,'reserve')
        self.assertEqual(len(read_split(directory,'reserve',True)[0]),25)
        with self.assertRaises(FileExistsError):freeze(directory,'unit-seed')
        with (directory/'assessment.jsonl').open('ab') as f:f.write(b'\n')
        with self.assertRaises(ValueError):read_split(directory,'assessment')

    def test_only_prompts_enter_adapter_job(self):
        self.task['expected']='SECRET_ANSWER_NOT_IN_PROMPT'
        path=self.root/'jobs';jobs(path,[self.task]);data=path.read_bytes()
        self.assertIn(self.task['prompt'].encode(),data)
        self.assertNotIn(b'SECRET_ANSWER',data);self.assertNotIn(b'expected',data)

    def test_exact_and_typed_json(self):
        self.assertTrue(score(self.task,receipt(),2048)['passed'])
        self.assertFalse(score(self.task,receipt('43'),2048)['passed'])
        task=dict(self.task,kind='json',expected={'n':1,'ok':True})
        for answer in ('{"n":true,"ok":true}','{"n":1,"n":1,"ok":true}','{"n":1,"ok":true,"extra":0}','{"n":NaN,"ok":true}'):
            self.assertFalse(score(task,receipt(answer),2048)['passed'])
        self.assertTrue(score(task,receipt('{"ok":true,"n":1}'),2048)['passed'])
        self.assertFalse(strict_equal(True,1))
        integer=dict(self.task,kind='integer',expected=42)
        self.assertTrue(score(integer,receipt('+0042'),2048)['passed'])
        self.assertFalse(score(integer,receipt('42.0'),2048)['passed'])

    def test_truncation_errors_empty_replacement_and_loops_never_pass(self):
        for fields in ({'finish':2},{'status':8},{'overflow':True},{'generated_tokens':0},
                       {'generated_tokens':2049},{'content':''},{'utf8_replacements':1},
                       {'reused_tokens':128},{'content':'a b c d e f g h '*20},{'status':False}):
            r=receipt();r.update(fields)
            self.assertFalse(score(self.task,r,2048)['passed'],fields)

    def write_receipts(self,rows):
        path=self.root/'receipts';path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');return path

    def valid(self):
        return [dict(kind='header',version=1,profile_sha256=self.profile_hash,backend='artalis.inkleberry'),
                dict(receipt('READY'),id='_warmup'),receipt(),dict(kind='end',execution_ok=True,cases=1,status=0)]

    def test_receipt_identity_completion_and_error_disposition(self):
        self.assertEqual(len(receipts(self.write_receipts(self.valid()),[self.task],self.profile_hash,2048)),1)
        variants=[self.valid()[:-1],self.valid()+[receipt()]]
        for mutate in ('profile','error','duplicate','empty','boolean'):
            rows=self.valid()
            if mutate=='profile':rows[0]['profile_sha256']='wrong'
            elif mutate=='error':rows[2]['status']=8
            elif mutate=='duplicate':rows[2]['id']='_warmup'
            elif mutate=='empty':rows[2]['generated_tokens']=0
            else:rows[-1]['status']=False
            variants.append(rows)
        for rows in variants:
            with self.assertRaises(ValueError):receipts(self.write_receipts(rows),[self.task],self.profile_hash,2048)

    def test_completed_but_wrong_is_not_quality_success(self):
        report=assess([self.task],[receipt('43')],self.profile,None)
        self.assertTrue(report['execution_complete']);self.assertFalse(report['all_tasks_passed'])
        self.assertEqual(report['passed'],0)

    def test_code_never_runs_without_sandbox_and_checks_mutation(self):
        task=dict(self.task,kind='code',language='python',inputs=[[1]],expected=[1])
        with self.assertRaises(RuntimeError):score(task,receipt('def solve(a): return 1'),2048)
        with patch('score.run_code',return_value=[dict(value=1,mutated=False)]):
            self.assertTrue(score(task,receipt('code'),2048,'sha256:'+'0'*64)['passed'])
        with patch('score.run_code',return_value=[dict(value=1,mutated=True)]):
            self.assertFalse(score(task,receipt('code'),2048,'sha256:'+'0'*64)['passed'])

    def test_hidden_test_oracles(self):
        self.assertEqual(code_value(0,3,[-1,0,2,3]),13)
        self.assertEqual(code_value(1,3,[-3,0,6,7]),3)
        self.assertEqual(code_value(2,3,[]),0)
        self.assertEqual(code_value(2,3,[-10,4]),14)
        self.assertEqual(code_value(3,3,[-1,3,4]),7)
        self.assertEqual(code_value(4,3,[1,2,0,3,4,5,-1]),3)


if __name__=='__main__':unittest.main()
