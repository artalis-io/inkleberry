#!/usr/bin/env python3
"""Receipt mutations for held-out native/HTTP parity; no GPU or Docker required."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_heldout_http as q
from precision_tradeoff import COPY, JSON_EXPECTED, REFERENCE_CODE


def metrics():
    m={k:0 for k in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs',
        'ifn_http_retained_responses','ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total','ifn_http_output_limits_total')}
    for reason in ('ok','cancelled','deadline','backpressure','shutdown','provider','notification','rejected'):
        m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']=158 if reason=='ok' else 12 if reason=='cancelled' else 0
    m.update(ifn_serving_ready=1,ifn_serving_jobs_admitted_total=170,ifn_serving_jobs_retired_total=170)
    return m


class Heldout(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.cases={};self.native={};self.logs=[]
        self.report=dict(server_loads=1,exit_status=0,seed=5090,entries=q.schedule(5090),interruptions=[],recoveries=[],baselines={},
            samples=[dict(rss_mib=100,vram_mib=1000,descriptors=5,threads=3)],
            checkpoints=[dict(rss_mib=100,vram_mib=1000,descriptors=5,threads=3)]*6,final_metrics=metrics())
        for kind in q.KINDS:
            text=COPY if kind=='copy' else json.dumps(JSON_EXPECTED) if kind=='json' else REFERENCE_CODE if kind=='code' else 'Short prose.'
            for target in q.TARGETS:
                key=kind,target;self.cases[key]=dict(text=f'{kind}/{target}',prompt_tokens=target or 100)
                self.native[key]=dict(content_sha256=hashlib.sha256(text.encode()).hexdigest(),generated_tokens=4,text=text)
        for i,e in enumerate(self.report['entries']):
            key=e['kind'],e['target'];c=self.cases[key];text=self.native[key]['text']
            self.write(f'request-{i:03d}',q.body(c,e['stream']),text,c['prompt_tokens'],4)
        for name in ('ALPHA','BETA'):
            self.report['baselines'][name]=self.write('baseline-'+name,q.Client.body(name,True),name,100,2)
        for r in range(6):
            for phase,name in [('before_output','ALPHA'),('during_output','BETA')]:
                folder=self.root/f'interrupt-{r}-{phase}';folder.mkdir()
                key=('copy',32768) if phase=='before_output' else ('prose',0)
                (folder/'request.json').write_text(json.dumps(q.body(self.cases[key],True)))
                identity=f'cancel-{r}-{phase}'
                self.logs.append(dict(type='request',event='finished',request_id=identity,outcome='cancelled',cleanup_complete=True,native_called=True))
                self.report['interruptions'].append(dict(run=r,phase=phase,request_id=identity))
                signature=self.write(f'probe-{r}-{phase}',q.Client.body(name,True),name,100,2)
                self.report['recoveries'].append(dict(run=r,phase=phase,probe=name,signature=signature))
        self.save_logs()

    def tearDown(self):self.tmp.cleanup()
    def save_logs(self):
        (self.root/'server.stderr.log').write_text(''.join(json.dumps(r)+'\n' for r in self.logs))
    def write(self,name,request,text,prompt,generated):
        folder=self.root/name;folder.mkdir();identity='req-'+name
        usage=dict(prompt_tokens=prompt,completion_tokens=generated,total_tokens=prompt+generated)
        if request['stream']:
            chunks=[dict(id=name,choices=[dict(delta=dict(content=text),finish_reason=None)]),
                dict(id=name,choices=[dict(delta={},finish_reason='stop')]),dict(id=name,choices=[],usage=usage)]
            payload=''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n\n'
        else:payload=json.dumps(dict(id=name,choices=[dict(message=dict(role='assistant',content=text),finish_reason='stop')],usage=usage))
        (folder/'request.json').write_text(json.dumps(request));(folder/'response.txt').write_text(payload)
        (folder/'metadata.json').write_text(json.dumps(dict(status=200,headers={'x-request-id':identity},elapsed_ns=1000000)))
        self.logs.append(dict(type='request',event='finished',request_id=identity,outcome='completed',response_complete=True,
            cleanup_complete=True,native_called=True,native_status=0,close_status=0,native_reason=0,native_finish=1,
            input_tokens=prompt,output_tokens=generated))
        return dict(sha256=hashlib.sha256(text.encode()).hexdigest(),usage=usage,finish='stop')
    def analyze(self,report=None):
        with patch.object(q,'code_check',return_value=dict(compiled_and_executed=True)):
            return q.analyze(self.root,self.report if report is None else report,self.cases,self.native,'unused')
    def mutate_json(self,path,change):
        p=self.root/path;data=json.loads(p.read_text());change(data);p.write_text(json.dumps(data))

    def test_quality_failures_remain_distinct_from_http_success(self):
        result=self.analyze();self.assertTrue(result['native_http_parity']);self.assertTrue(result['transport_and_recovery_passed'])
        self.assertEqual(result['passed_cases'],9)
    def test_schedule_is_complete_replayable_and_seeded(self):
        plan=q.schedule(5090);self.assertEqual(len(plan),144);self.assertEqual(plan,q.schedule(5090));self.assertNotEqual(plan,q.schedule(5091))
        self.assertEqual(len({(x['kind'],x['target'],x['run'],x['stream']) for x in plan}),144)
        self.assertEqual(sum(x['warmup'] for x in plan),24)
    def test_missing_reordered_or_duplicate_repetitions_rejected(self):
        for change in (lambda r:r['entries'].pop(),lambda r:r['entries'].reverse(),lambda r:r['entries'].__setitem__(1,r['entries'][0])):
            report=copy.deepcopy(self.report);change(report)
            with self.assertRaises(ValueError):self.analyze(report)
    def test_changed_request_rejected(self):
        self.mutate_json('request-000/request.json',lambda d:d.update(temperature=.5))
        with self.assertRaises(ValueError):self.analyze()
    def test_changed_content_rejected(self):
        i=next(i for i,e in enumerate(self.report['entries']) if not e['stream'])
        self.mutate_json(f'request-{i:03d}/response.txt',lambda d:d['choices'][0]['message'].update(content='wrong'))
        with self.assertRaises(ValueError):self.analyze()
    def test_wrong_usage_finish_or_http_failure_rejected(self):
        i=next(i for i,e in enumerate(self.report['entries']) if not e['stream']);p=self.root/f'request-{i:03d}/response.txt';original=p.read_text()
        for change in (lambda d:d['usage'].update(completion_tokens=True),lambda d:d['usage'].update(total_tokens=1),lambda d:d['choices'][0].update(finish_reason='length')):
            d=json.loads(original);change(d);p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):self.analyze()
        p.write_text(original);self.mutate_json(f'request-{i:03d}/metadata.json',lambda d:d.update(status=503))
        with self.assertRaises(ValueError):self.analyze()
    def test_truncated_or_mixed_sse_rejected(self):
        i=next(i for i,e in enumerate(self.report['entries']) if e['stream']);p=self.root/f'request-{i:03d}/response.txt';text=p.read_text()
        for changed in (text.replace('data: [DONE]\n\n',''),text+'data: [DONE]\n\n',text.replace(f'"id": "request-{i:03d}"','"id": "different"',1)):
            p.write_text(changed)
            with self.assertRaises(ValueError):self.analyze()
    def test_cleanup_usage_or_response_lifecycle_mismatch_rejected(self):
        original=copy.deepcopy(self.logs)
        for key,value in [('cleanup_complete',False),('native_called',False),('response_complete',False),('output_tokens',5)]:
            self.logs=copy.deepcopy(original);self.logs[0][key]=value;self.save_logs()
            with self.assertRaises(ValueError):self.analyze()
    def test_probe_receipts_are_rechecked(self):
        self.mutate_json('probe-0-before_output/request.json',lambda d:d.update(max_tokens=65))
        with self.assertRaises(ValueError):self.analyze()
    def test_missing_or_unproven_cancellation_rejected(self):
        report=copy.deepcopy(self.report);report['interruptions'].pop()
        with self.assertRaises(ValueError):self.analyze(report)
        log=next(x for x in self.logs if x['request_id']=='cancel-0-during_output');log['native_called']=False;self.save_logs()
        with self.assertRaises(ValueError):self.analyze()
    def test_missing_telemetry_nan_growth_or_extra_jobs_rejected(self):
        for mutate in (lambda r:r['samples'].clear(),lambda r:r['checkpoints'].pop(),
            lambda r:r['checkpoints'].__setitem__(5,dict(rss_mib=float('nan'),vram_mib=1000,descriptors=5,threads=3)),
            lambda r:r['checkpoints'].__setitem__(5,dict(rss_mib=400,vram_mib=1000,descriptors=5,threads=3)),
            lambda r:r['final_metrics'].update(ifn_serving_jobs_retired_total=171)):
            report=copy.deepcopy(self.report);mutate(report)
            with self.assertRaises(ValueError):self.analyze(report)
    def test_worker_recreation_or_failed_shutdown_rejected(self):
        for field,value in [('server_loads',2),('exit_status',1)]:
            report=copy.deepcopy(self.report);report[field]=value
            with self.assertRaises(ValueError):self.analyze(report)
    def test_only_epoll_archive_admitted(self):
        with patch.object(q.subprocess,'check_output',return_value='event_ctx.o\nevent_epoll.o\nevent_dispatch.o\n'):
            q.epoll_archive(Path('/unused'))
        for text in ('event_pollcomp.o\n','event_epoll.o\nevent_poll.o\n',''):
            with patch.object(q.subprocess,'check_output',return_value=text),self.assertRaises(ValueError):q.epoll_archive(Path('/unused'))


if __name__=='__main__':unittest.main()
