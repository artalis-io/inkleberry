#!/usr/bin/env python3
"""Receipt mutations for persistent B2 qualification, no CUDA execution."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import cohort_soak as q


class Soak(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.terminals={};self.serial=0
        self.report=dict(seed=5090,cycles=1,requested_seconds=60,measured_seconds=61,
            server_loads=1,episodes=[],checkpoints=[],sample_count=1,long_tokens=16384,baselines={})
        self.sample=dict(rss_mib=100,vram_mib=200,descriptors=8,threads=3,cpu_seconds=1,time_ns=1)
        (self.root/'resources.jsonl').write_text(json.dumps(self.sample)+'\n')
        for name in ('ALPHA','BETA','anchor','long'):
            _,signature=self.receipt('baseline-'+name,'anchor' if name=='anchor' else 'long' if name=='long' else name)
            self.report['baselines'][name]=signature
        for _ in range(2):self.native('completed',32,2)
        cancelled=deadline=0
        for cycle in range(2):
            for action in q.block(5090,cycle):
                before=self.metrics(cancelled,deadline)
                labels={'short_pair':['short-0','short-1'],'long_prompt':['anchor','long'],
                    'slot_reuse':['anchor','short-0','short-1','short-2'],'pending_cancel':['anchor','anchor'],
                    'slow_reader':['anchor','short-0'],'deadline':['short-0']}[action]
                e=dict(cycle=cycle,action=action,before=before,responses=[],elapsed_seconds=cycle*3601)
                for i,label in enumerate(labels):
                    path,_=self.receipt(f'{cycle}-{action}-{i}',label)
                    e['responses'].append((label,path))
                path,_=self.receipt(f'{cycle}-{action}-probe','BETA');e['probe']=path
                if action=='pending_cancel':
                    cancelled+=1;self.native('cancelled',16384,0)
                    e['pending']=[dict(completed_slices_before_disconnect=1)]
                if action=='deadline':
                    deadline+=1;e['deadline_id']=self.native('deadline',32,100)
                    self.terminals[e['deadline_id']]['response_complete']=False
                    e['deadline_truncated']=True;e['deadline_wire']=f'{cycle}-deadline.txt'
                    (self.root/e['deadline_wire']).write_text('data: {"choices":[]}\n\n')
                if action=='slow_reader':e['pause_seconds']=2
                e['after']=self.metrics(cancelled,deadline);self.report['episodes'].append(e)
            self.report['checkpoints'].append(self.sample.copy())
    def tearDown(self):self.tmp.cleanup()
    def native(self,outcome,tokens,output):
        self.serial+=1;key='request-'+str(self.serial)
        self.terminals[key]=dict(event='finished',outcome=outcome,cleanup_complete=True,response_complete=True,native_called=True,native_status=0,close_status=0,
            input_tokens=tokens,output_tokens=output,error_code='deadline_exceeded' if outcome=='deadline' else 'none')
        return key
    def receipt(self,name,label):
        text='COPY' if label=='anchor' else 'BETA' if label=='BETA' else 'ALPHA'
        body=dict(messages=[dict(role='user',content=q.CASES[[n for n,_ in q.CASES].index('copy')][1] if label=='anchor' else text)],stream=True)
        tokens=16384 if label=='long' else 32
        body['_tokens']=tokens
        usage=dict(prompt_tokens=tokens,completion_tokens=2,total_tokens=tokens+2)
        key=self.native('completed',tokens,2)
        payload='data: '+json.dumps(dict(id='completion-'+key,choices=[dict(delta=dict(content=text),finish_reason='stop')],usage=usage))+'\n\ndata: [DONE]\n\n'
        path=self.root/(name+'.sse');path.write_text(payload)
        path.with_suffix('.request.json').write_text(json.dumps(body))
        path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=200,seconds=.1,
            headers={'x-request-id':key,'x-inkleberry-execution-profile':q.PROFILE})))
        return path.name,dict(sha256=hashlib.sha256(text.encode()).hexdigest(),usage=usage,finish='stop')
    def metrics(self,cancelled,deadline):
        m={k:0 for k in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs','ifn_http_retained_responses',
            'ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total','ifn_http_output_limits_total')}
        m.update(ifn_serving_ready=1,ifn_serving_prefill_slices_enabled=1,ifn_serving_jobs_admitted_total=1,ifn_serving_jobs_retired_total=1)
        for reason in ('provider','notification','rejected','backpressure','shutdown','cancelled','deadline'):
            m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']=cancelled if reason=='cancelled' else deadline if reason=='deadline' else 0
        return m
    def grade(self,report=None):
        with patch.object(q,'count_request',side_effect=lambda c,m,b,p:b['_tokens']),patch.object(q,'score',side_effect=lambda n,s,_:self.assertEqual(s,'COPY')):
            return q.grade(self.root,None,None,report or self.report,self.terminals)
    def test_complete_regrade(self):self.assertTrue(self.grade()['passed'])
    def test_incomplete_or_restarted(self):
        for key,value in [('server_loads',2),('cycles',0),('measured_seconds',59),('sample_count',0)]:
            bad=copy.deepcopy(self.report);bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.grade(bad)
    def test_missing_probe_response_or_episode(self):
        for field in ('probe','responses','episode'):
            bad=copy.deepcopy(self.report)
            if field=='episode':bad['episodes'].pop()
            else:bad['episodes'][0][field]=[] if field=='responses' else ''
            with self.subTest(field=field),self.assertRaises(ValueError):self.grade(bad)
    def test_resource_growth(self):
        bad=copy.deepcopy(self.report);bad['checkpoints'][-1]['rss_mib']=357
        with self.assertRaises(ValueError):self.grade(bad)
    def test_cancelled_prompt_cannot_generate(self):
        v=next(v for v in self.terminals.values() if v['outcome']=='cancelled');v['output_tokens']=1
        with self.assertRaises(ValueError):self.grade()
    def test_wire_corruption_rejected(self):
        path=self.root/self.report['episodes'][0]['probe'];path.write_text(path.read_text().replace('BETA','WRONG'))
        with self.assertRaises(ValueError):self.grade()
    def test_deadline_must_abort_and_retire(self):
        episode=next(e for e in self.report['episodes'] if e['action']=='deadline')
        (self.root/episode['deadline_wire']).write_text('data: [DONE]\n\n')
        with self.assertRaises(ValueError):self.grade()
    def test_seed_replays_complete_matrix(self):
        self.assertEqual(q.block(5090,1),q.block(5090,1))
        self.assertEqual(set(q.block(5090,1)),set(q.ACTIONS))

if __name__=='__main__':unittest.main()
