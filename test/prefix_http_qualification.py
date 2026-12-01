#!/usr/bin/env python3
"""Reject incorrect cache evidence without needing a GPU or Docker."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_prefix_http as q
from precision_tradeoff import COPY


def metrics(jobs,hits,tokens):
    m={k:0 for k in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs','ifn_http_retained_responses',
        'ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total','ifn_http_output_limits_total')}
    for r in ('ok','cancelled','deadline','backpressure','shutdown','provider','notification','rejected'):
        m[f'ifn_serving_jobs_total{{outcome="{r}"}}']=jobs-1 if r=='ok' else 1 if r=='cancelled' else 0
    m.update(ifn_serving_ready=1,ifn_serving_jobs_admitted_total=jobs,ifn_serving_jobs_retired_total=jobs,
        ifn_serving_prefix_cache_enabled=1,ifn_serving_prefix_reused_tokens_total=tokens,ifn_serving_prefix_reuse_requests_total=hits)
    return m


class Prefix(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.case=dict(text='fixture',prompt_tokens=8192);self.native=dict(content_sha256=hashlib.sha256(COPY.encode()).hexdigest(),generated_tokens=4)
        self.report=dict(exit_status=0,server_loads=1,entries=[],cancellations=[dict(kind='copy',target=8192,request_id='cancel')],
            samples=[dict(rss_mib=100,vram_mib=1000,descriptors=5,threads=3)],
            checkpoints=[dict(rss_mib=100,vram_mib=1000,descriptors=5,threads=3)],final_metrics=metrics(7,5,40000))
        logs=[dict(type='request',event='finished',request_id='cancel',outcome='cancelled',native_called=True,cleanup_complete=True)]
        for r in range(6):
            request=q.body(self.case,bool(r%2));folder=self.root/f'request-{r:03d}';folder.mkdir()
            usage=dict(prompt_tokens=8192,completion_tokens=4,total_tokens=8196);identity=f'req-{r}'
            if request['stream']:
                frames=[dict(id=identity,choices=[dict(delta=dict(content=COPY),finish_reason=None)]),
                    dict(id=identity,choices=[dict(delta={},finish_reason='stop')]),dict(id=identity,choices=[],usage=usage)]
                payload=''.join('data: '+json.dumps(c)+'\n\n' for c in frames)+'data: [DONE]\n\n'
            else:payload=json.dumps(dict(id=identity,choices=[dict(message=dict(role='assistant',content=COPY),finish_reason='stop')],usage=usage))
            (folder/'request.json').write_text(json.dumps(request));(folder/'response.txt').write_text(payload)
            (folder/'metadata.json').write_text(json.dumps(dict(status=200,headers={'x-request-id':identity},elapsed_ns=1000000)))
            self.report['entries'].append(dict(kind='copy',target=8192,run=r,before=metrics(r+1,max(0,r-1),max(0,r-1)*8000),after=metrics(r+2,r,r*8000)))
            logs.append(dict(type='request',event='finished',request_id=identity,outcome='completed',native_called=True,cleanup_complete=True,
                response_complete=True,native_reason=0,native_status=0,close_status=0,native_finish=1,input_tokens=8192,output_tokens=4,first_output_ns=1000000))
        (self.root/'server.stderr.log').write_text(''.join(json.dumps(r)+'\n' for r in logs))
    def tearDown(self):self.tmp.cleanup()
    def grade(self,report=None):
        with patch.object(q,'KINDS',('copy',)),patch.object(q,'TARGETS',(8192,)):
            return q.grade(self.root,self.report if report is None else report,{('copy',8192):self.case},{('copy',8192):self.native},'unused')
    def test_valid_real_hit_accounting(self):
        self.assertTrue(self.grade()['passed']);self.assertEqual(self.grade()['cases'][0]['reused_tokens'],[0,8000,8000,8000,8000,8000])
    def test_cold_hit_warm_miss_and_forged_hit_count_rejected(self):
        for r,key,value in [(0,q.TOKENS,1),(1,q.TOKENS,0),(1,q.HITS,0),(1,q.TOKENS,9000)]:
            report=copy.deepcopy(self.report);report['entries'][r]['after'][key]=value
            with self.assertRaises(ValueError):self.grade(report)
    def test_missing_work_restart_cancellation_and_resources_rejected(self):
        for mutate in (lambda r:r['entries'].pop(),lambda r:r['cancellations'].clear(),lambda r:r.update(server_loads=2),
            lambda r:r.update(exit_status=1),lambda r:r['samples'].clear(),lambda r:r['samples'][0].update(rss_mib=float('nan'))):
            report=copy.deepcopy(self.report);mutate(report)
            with self.assertRaises(ValueError):self.grade(report)
    def test_changed_answer_and_incomplete_sse_rejected(self):
        p=self.root/'request-000/response.txt';original=p.read_text()
        d=json.loads(original);d['choices'][0]['message']['content']='wrong';p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.grade()
        p.write_text(original)
        stream=self.root/'request-001/response.txt';stream.write_text(stream.read_text().replace('data: [DONE]\n\n',''))
        with self.assertRaises(ValueError):self.grade()



if __name__=='__main__':unittest.main()
