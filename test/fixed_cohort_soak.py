#!/usr/bin/env python3
"""Independent receipt mutations for fixed-cohort endurance, without GPU claims."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import fixed_cohort_soak as q
import cohort_soak as common


class Fixed(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.terminals={};self.serial=0
        self.sample=dict(rss_mib=100,vram_mib=200,descriptors=8,threads=3,cpu_seconds=1,time_ns=1)
        (self.root/'resources.jsonl').write_text(json.dumps(self.sample)+'\n')
        self.report=dict(mode='fixed',profile=q.PROFILE,seed=5090,cycles=1,requested_seconds=60,
            measured_seconds=61,server_loads=1,episodes=[],checkpoints=[self.sample.copy(),self.sample.copy()],
            sample_count=1,baselines={},start_metrics={'ifn_serving_jobs_admitted_total':0})
        for label in ('ALPHA','BETA','copy','extraction'):
            path=self.receipt(label)
            self.report['baselines'][label]=self.signature(label)
            (self.root/path).rename(self.root/f'baseline-{label}.sse')
            for ext in ('.request.json','.metadata.json'):
                (self.root/path).with_suffix(ext).rename((self.root/f'baseline-{label}.sse').with_suffix(ext))
        labels={'solo':['ALPHA'],'pair':['copy','extraction'],'tools':['tool0','BETA','tool1','BETA'],
                'cancel':['extraction'],'slow_reader':['copy','ALPHA'],'deadline':['BETA']}
        for cycle in range(2):
            for action in q.block(5090,cycle):
                e=dict(cycle=cycle,action=action,before=self.metrics(),responses=[],elapsed_seconds=cycle*3601)
                for label in labels[action]:e['responses'].append((label,self.receipt(label,stream=action!='solo')))
                if action in ('cancel','deadline'):
                    identity=self.native('cancelled' if action=='cancel' else 'deadline')
                    self.terminals[identity]['response_complete']=False
                    wire=f'injected-{self.serial}.sse';(self.root/wire).write_text('data: '+json.dumps(dict(id='injected-'+identity,choices=[dict(delta=dict(content='partial'))]))+'\n\n')
                    (self.root/wire).with_suffix('.request.json').write_text(json.dumps(dict(messages=[dict(role='user',content='injected')],_tokens=32)))
                    (self.root/wire).with_suffix('.metadata.json').write_text(json.dumps(dict(status=200,headers={'x-request-id':identity,'x-inkleberry-execution-profile':q.PROFILE})))
                    e['injection']=dict(request_id=identity,wire=wire,peer_active=1,before_cancel_active=2)
                if action=='slow_reader':e['pause_seconds']=2
                e['probe']=self.receipt('BETA');e['after']=self.metrics();self.report['episodes'].append(e)
        self.report['end_metrics']=self.metrics()
    def tearDown(self):self.tmp.cleanup()
    def native(self,outcome):
        self.serial+=1;key='request-'+str(self.serial)
        self.terminals[key]=dict(event='finished',outcome=outcome,native_called=True,cleanup_complete=True,
            response_complete=True,native_status=0,close_status=0,error_code='none',input_tokens=32,output_tokens=2)
        return key
    def metrics(self):
        m={k:0 for k in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs',
            'ifn_http_retained_responses','ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total',
            'ifn_http_output_limits_total','ifn_serving_refill_enabled','ifn_serving_prefill_slices_enabled','ifn_serving_prefix_cache_enabled')}
        m.update(ifn_serving_ready=1,ifn_serving_throughput_enabled=1,
            ifn_serving_jobs_admitted_total=len(self.terminals),ifn_serving_jobs_retired_total=len(self.terminals))
        for reason in ('provider','notification','rejected','backpressure','shutdown','cancelled','deadline'):
            m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']=sum(x['outcome']==reason for x in self.terminals.values())
        return m
    def signature(self,label):
        text={'copy':'COPY','extraction':'EXTRACT'}.get(label,label)
        return dict(sha256=hashlib.sha256(text.encode()).hexdigest(),finish='stop',
            usage=dict(prompt_tokens=32,completion_tokens=2,total_tokens=34))
    def receipt(self,label,stream=True):
        identity=self.native('completed');path=self.root/(identity+'.sse')
        text={'copy':'COPY','extraction':'EXTRACT','tool1':q.VALUE}.get(label,label)
        prompt=next(p for n,p in q.CASES if n==label) if label in ('copy','extraction') else text
        body=dict(messages=[dict(role='user',content=prompt)],stream=stream,_tokens=32)
        usage=dict(prompt_tokens=32,completion_tokens=2,total_tokens=34)
        delta=dict(content=text);finish='stop'
        if label.startswith('tool'):
            call=dict(id='call-fixture',type='function',function=dict(name='lookup_record',arguments=json.dumps({'id':q.RECORD})))
            body['tools']=[q.SPEC]
            if label=='tool0':delta=dict(tool_calls=[dict(index=0,**call)]);finish='tool_calls'
            else:body['messages']+=[dict(role='assistant',tool_calls=[call]),dict(role='tool',tool_call_id=call['id'],content=json.dumps({'value':q.VALUE}))]
        if stream:
            payload='data: '+json.dumps(dict(id='completion-'+identity,choices=[dict(delta=delta,finish_reason=finish)],usage=usage))+'\n\ndata: [DONE]\n\n'
        else:payload=json.dumps(dict(id='completion-'+identity,choices=[dict(message=delta,finish_reason=finish)],usage=usage))
        path.write_text(payload)
        path.with_suffix('.request.json').write_text(json.dumps(body))
        path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=200,seconds=.1,
            headers={'x-request-id':identity,'x-inkleberry-execution-profile':q.PROFILE})))
        return path.name
    def grade(self,report=None):
        counter=lambda c,m,b,p:b['_tokens']
        with patch.object(q,'count_request',side_effect=counter),patch.object(common,'count_request',side_effect=counter), \
             patch.object(common,'score',side_effect=lambda n,s,_:self.assertEqual(s,'COPY' if n=='copy' else 'EXTRACT')):
            return q.grade(self.root,None,None,report or self.report,self.terminals)
    def test_complete_regrade(self):
        r=self.grade();self.assertTrue(r['passed']);self.assertEqual(r['active_cancellations'],2)
    def test_missing_work_duration_mode_or_worker(self):
        for key,value in [('cycles',0),('server_loads',2),('measured_seconds',59),('profile','grouped-mma-v1'),('mode','refill'),('sample_count',0),('measured_seconds',float('nan')),('server_loads',True),('sample_count',True)]:
            bad=copy.deepcopy(self.report);bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.grade(bad)
        for key in ('responses','probe'):
            bad=copy.deepcopy(self.report);bad['episodes'][0][key]=[] if key=='responses' else ''
            with self.assertRaises((ValueError,FileNotFoundError)):self.grade(bad)
    def test_ordinary_native_error_is_never_an_accepted_injection(self):
        for field,value in [('outcome','deadline'),('native_status',11),('close_status',9),('response_complete',False),('cleanup_complete',False)]:
            identity=next(iter(self.terminals));original=self.terminals[identity].copy();self.terminals[identity][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.grade()
            self.terminals[identity]=original
    def test_peer_witness_and_missing_terminal(self):
        bad=copy.deepcopy(self.report)
        next(e for e in bad['episodes'] if e['action']=='cancel')['injection']['before_cancel_active']=1
        with self.assertRaises(ValueError):self.grade(bad)
        self.terminals.pop(next(iter(self.terminals)))
        with self.assertRaises(KeyError):self.grade()
    def test_resource_growth_and_mode_drift(self):
        for field,value in [('rss_mib',400),('threads',4),('descriptors',20)]:
            bad=copy.deepcopy(self.report);bad['checkpoints'][-1][field]=value
            with self.assertRaises(ValueError):self.grade(bad)
        bad=copy.deepcopy(self.report);bad['episodes'][0]['after']['ifn_serving_refill_enabled']=1
        with self.assertRaises(ValueError):self.grade(bad)
    def test_wire_and_tool_result_corruption(self):
        path=self.root/self.report['episodes'][0]['probe'];original=path.read_text();path.write_text(original.replace('BETA','WRONG'))
        with self.assertRaises(ValueError):self.grade()
        path.write_text(original)
        tool=next(p for e in self.report['episodes'] for label,p in e['responses'] if label=='tool1')
        p=(self.root/tool).with_suffix('.request.json');body=json.loads(p.read_text());body['messages'][2]['tool_call_id']='stale';p.write_text(json.dumps(body))
        with self.assertRaises(ValueError):self.grade()
    def test_injection_must_be_an_active_abort(self):
        e=next(e for e in self.report['episodes'] if e['action']=='deadline')
        p=self.root/e['injection']['wire'];p.write_text('data: [DONE]\n\n')
        with self.assertRaises(ValueError):self.grade()
    def test_invalid_timing_and_device_sample(self):
        path=(self.root/self.report['episodes'][0]['probe']).with_suffix('.metadata.json')
        meta=json.loads(path.read_text());meta['seconds']=float('nan');path.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):self.grade()

    def test_real_cli_selects_fixed_mode_and_preserves_ar_default(self):
        import qualify_cohort_http as runner
        for name in ('server','provider','counter'):(self.root/name).touch()
        base=['qualify','--server',str(self.root/'server'),'--provider',str(self.root/'provider'),
              '--counter',str(self.root/'counter'),'--model',str(self.root),'--output',str(self.root/'out'),
              '--gpu','fake','--source-revision','0'*40,'--child','--soak']
        for profile in ('ar','mtp1'):
            with patch.object(sys,'argv',base+['--profile',profile]),patch.object(runner,'campaign') as campaign:
                runner.main();a=campaign.call_args.args[0]
                self.assertEqual(a.refill,profile=='ar');self.assertEqual(a.prefill_slices,profile=='ar')
                self.assertEqual(a.tools,profile=='mtp1')
        for flag in ('--refill','--prefill-slices','--prefill-fairness'):
            import contextlib,io
            with patch.object(sys,'argv',base+['--profile','mtp1',flag]),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                runner.main()

    def test_sampler_open_failure_is_reported(self):
        report={};sampler=common.Sampler(self.root/'missing',1,'fake');sampler.start()
        with self.assertRaises(ValueError):sampler.close(report)

if __name__=='__main__':unittest.main()
