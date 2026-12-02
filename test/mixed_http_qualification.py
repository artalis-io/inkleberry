#!/usr/bin/env python3
"""Adversarial acceptance tests for mixed native HTTP qualification receipts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_mixed_http as q


def metrics(cancelled=0,rejected=0):
    m={k:0 for k in ['ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs',
        'ifn_http_retained_responses','ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total',
        'ifn_http_output_limits_total']}
    for reason in ['ok','cancelled','deadline','backpressure','shutdown','provider','notification','rejected']:
        m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']=cancelled if reason=='cancelled' else 0
    m.update(ifn_serving_ready=1,ifn_serving_jobs_admitted_total=cancelled,ifn_serving_jobs_retired_total=cancelled)
    m['ifn_http_errors_total{status="429"}']=rejected
    return m


class Mixed(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.records=[];self.paths=[];cancelled=0;rejected=0
        prefix=getattr(self,'prefix_cache',False)
        self.report=dict(seed=5090,repetitions=1,exit_status=0,episodes=[],prefix_cache=prefix,
            seconds=60 if prefix else 0,measured_seconds=61,server_loads=1,
            samples=[dict(rss_mib=100,vram_mib=200,descriptors=5,threads=3)],
            baselines={name:dict(content=name,usage=dict(prompt_tokens=32,completion_tokens=2)) for name in ['ALPHA','BETA']},
            checkpoints=[dict(rss_mib=100,vram_mib=200,descriptors=5,threads=3)]*2)
        for entry in q.schedule(5090,1,prefix):
            e=dict(entry,before=metrics(cancelled,rejected),responses=[],cancelled=[]);action=entry['action']
            cancelled+=2 if action=='queued_reset' else int(action in ('active_reset','decode_reset','prefix_reuse'))
            rejected+=int(action=='long_short');e['after']=metrics(cancelled,rejected)
            for n in range(2 if action=='queued_reset' else int(action in ('active_reset','decode_reset','prefix_reuse'))):
                folder=self.root/f'cancel-{len(self.records)}';folder.mkdir();identity='req-'+folder.name
                (folder/'admission.json').write_text(json.dumps(dict(request_id=identity)))
                queued=action=='queued_reset' and n==0
                e['cancelled'].append(dict(trace=folder.name,queued=queued))
                self.records.append(dict(event='finished',request_id=identity,cleanup_complete=True,native_called=not queued,outcome='disconnected'))
            labels=(['cache-cold','cache-warm','cache-changed','cache-replay','recovery'] if action=='prefix_reuse' else
                (['long-tool' if action=='long_short' else 'slow-tool' if action=='slow_reader' else 'tool-result'] if action in ('long_short','tool_short','slow_reader') else [])+['queued-short','recovery'])
            if action=='slow_reader':e['reader_pause_seconds']=2.01
            for label in labels:
                folder=self.root/f'request-{len(self.paths)}';folder.mkdir();self.paths.append(folder)
                tokens=32768 if label in ('long-tool','slow-tool') or label.startswith('cache-') else 16384 if label=='tool-result' else 32
                request=dict(_fixture_tokens=tokens,stream=False)
                (folder/'request.json').write_text(json.dumps(request))
                message=dict(role='assistant',content='ALPHA' if label=='queued-short' else 'BETA' if label=='recovery' else 'cobalt-river-4371')
                finish='stop'
                if label in ('long-tool','slow-tool') or label.startswith('cache-'):
                    message=dict(role='assistant',content=None,tool_calls=[dict(id='call-1',type='function',
                        function=dict(name='lookup_record',arguments=json.dumps(dict(id='ORDER-B-935' if label=='cache-changed' else 'ORDER-A-935'))))]);finish='tool_calls'
                usage=dict(prompt_tokens=tokens,completion_tokens=2)
                (folder/'response.txt').write_text(json.dumps(dict(id=folder.name,choices=[dict(message=message,finish_reason=finish)],usage=usage)))
                identity='req-'+folder.name
                (folder/'admission.json').write_text(json.dumps(dict(request_id=identity)))
                (folder/'metadata.json').write_text(json.dumps(dict(status=200,headers={'x-request-id':identity},elapsed_ns=1000000)))
                self.records.append(dict(event='finished',request_id=identity,cleanup_complete=True,native_called=True,
                    outcome='completed',response_complete=True,input_tokens=tokens,output_tokens=2,
                    native_status=0,close_status=0,queue_ns=1000000,first_output_ns=2000000))
                item=dict(trace=folder.name,label=label,expected={'answer':'fabricated-credit-is-ignored'})
                if label.startswith('cache-'):
                    before=metrics();after=metrics()
                    before.update(ifn_serving_prefix_reused_tokens_total=0,ifn_serving_prefix_reuse_requests_total=0)
                    after.update(ifn_serving_prefix_cache_enabled=1,ifn_serving_prefix_reused_tokens_total=0 if label=='cache-cold' else 32768,
                        ifn_serving_prefix_reuse_requests_total=0 if label=='cache-cold' else 1)
                    after['ifn_serving_jobs_admitted_total']=after['ifn_serving_jobs_retired_total']=1
                    after['ifn_serving_jobs_total{outcome="ok"}']=1
                    item.update(cache_before=before,cache_after=after)
                e['responses'].append(item)
            self.report['episodes'].append(e)
        if prefix:
            total=sum(len(e['responses'])+len(e['cancelled']) for e in self.report['episodes'])+3
            self.report['final_metrics']=metrics(cancelled,rejected)
            self.report['final_metrics'].update(ifn_serving_jobs_admitted_total=total,ifn_serving_jobs_retired_total=total)
            self.report['final_metrics']['ifn_serving_jobs_total{outcome="ok"}']=total-cancelled
            for i in range(3):self.records.append(dict(event='finished',request_id='baseline-'+str(i),cleanup_complete=True))
        self.write_records()
    def tearDown(self):self.temp.cleanup()
    def write_records(self):
        (self.root/'server.stderr.log').write_text(''.join(json.dumps(dict(type='request',**r))+'\n' for r in self.records))
    def grade(self,report=None):
        with patch.object(q,'count_request',side_effect=lambda c,m,b,p:b['_fixture_tokens']):
            return q.grade(self.root,None,None,self.report if report is None else report)
    def test_counter_selects_public_chat_or_tool_interface(self):
        request=q.Client.body('ALPHA',True)
        with patch.object(q.subprocess,'check_output',return_value='123') as counter:
            self.assertEqual(q.count_request(Path('/counter'),self.root,request,self.root/'plain.json'),123)
        self.assertNotIn('--tools',counter.call_args.args[0])
        self.assertEqual((self.root/'plain.txt').read_text(),request['messages'][0]['content'])
        self.assertEqual(json.loads((self.root/'plain.json').read_text()),request)
        with patch.object(q,'tool_count',return_value=456) as tool:
            body=dict(request,tools=[{'type':'function'}])
            self.assertEqual(q.count_request(Path('/counter'),self.root,body,self.root/'tools.json'),456)
            tool.assert_called_once()
        for messages in [[],[{'role':'assistant','content':'x'}],[{'role':'user','content':'x'}]*2]:
            with self.assertRaises(ValueError):q.count_request(Path('/counter'),self.root,dict(messages=messages),self.root/'bad.json')

    def test_log_reader_waits_for_complete_lines_and_correlates_admission(self):
        path=self.root/'partial.log';record=dict(type='request',event='admitted',request_id='req-1')
        path.write_text(json.dumps(record)+'\n'+json.dumps(record)[:20])
        self.assertEqual(q.request_records(path),[record])
        folder=self.paths[0];(folder/'admission.json').write_text('{"request_id":"wrong"}')
        with self.assertRaises(ValueError):self.grade()

    def test_slow_tokenizer_work_is_prepared_outside_contention(self):
        args=SimpleNamespace(output=self.root,counter=None,model=None)
        work=q.Workload(None,args);request=q.Client.body('ALPHA',True)
        with patch.object(q,'count_request',return_value=32) as counter:
            self.assertEqual(work.prepare(request),32)
            work.pending.append(object())
            self.assertEqual(work.prepare(request),32);counter.assert_called_once()
            with self.assertRaises(ValueError):work.prepare(q.Client.body('BETA'))
            counter.assert_called_once()

    def test_mixed_or_reused_completion_identity_is_rejected(self):
        def stream(ids):return ''.join('data: '+json.dumps(dict(id=i,choices=[]))+'\n\n' for i in ids)+'data: [DONE]\n\n'
        self.assertEqual(q.response_identity(stream(['one','one']),True),'one')
        for raw in [stream(['one','two']),stream([None]),stream([])]:
            with self.assertRaises(ValueError):q.response_identity(raw,True)
        folder=self.paths[-1];value=json.loads((folder/'response.txt').read_text())
        value['id']=self.paths[0].name;(folder/'response.txt').write_text(json.dumps(value))
        with self.assertRaises(ValueError):self.grade()

    def test_gb10_uses_rss_and_headroom_without_inventing_vram(self):
        report=copy.deepcopy(self.report)
        for sample in report['checkpoints']:
            sample.update(gpu_name='NVIDIA GB10',gpu_memory_kind='unified',vram_mib=None,
                system_memory_available_mib=81920)
        self.assertTrue(self.grade(report)['passed'])
        report['checkpoints'][-1]['system_memory_available_mib']=8191
        with self.assertRaises(ValueError):self.grade(report)

    def test_seed_replays_every_action_and_warmup(self):
        self.assertEqual(q.schedule(1,5),q.schedule(1,5));self.assertNotEqual(q.schedule(1,5),q.schedule(2,5))
        for rep in range(6):self.assertEqual({e['action'] for e in q.schedule(1,5) if e['repetition']==rep},set(q.ACTIONS))
    def test_complete_wire_and_lifecycle_matrix_passes(self):
        result=self.grade();self.assertTrue(result['passed']);self.assertEqual(result['queued_cancellations_without_native'],2)
        self.assertEqual(result['queue_seconds']['count'],5)
        self.assertEqual(set(result['measured_actions']),set(q.ACTIONS))
    def test_failure_empty_or_fabricated_pass_cannot_qualify(self):
        for mutate in [lambda r:r.update(episodes=[],passed=True),lambda r:r.update(exit_status=1),
            lambda r:r.update(samples=[]),lambda r:r['episodes'][0].update(responses=[]),
            lambda r:r['episodes'].reverse(),lambda r:r['episodes'][0]['after'].update(ifn_serving_retained_jobs=1)]:
            report=copy.deepcopy(self.report);mutate(report)
            with self.assertRaises((ValueError,KeyError)):self.grade(report)
    def test_wrong_answer_usage_errors_or_identity_are_rejected(self):
        folder=next(p for p in self.paths if json.loads((p/'request.json').read_text())['_fixture_tokens']==32)
        original=(folder/'response.txt').read_text()
        for change in ['answer','finish','usage']:
            value=json.loads(original)
            if change=='answer':value['choices'][0]['message']['content']='WRONG'
            if change=='finish':value['choices'][0]['finish_reason']='length'
            if change=='usage':value['usage']['prompt_tokens']+=1
            (folder/'response.txt').write_text(json.dumps(value))
            with self.assertRaises(ValueError):self.grade()
        (folder/'response.txt').write_text(original)
        metadata=json.loads((folder/'metadata.json').read_text());metadata['status']=503
        (folder/'metadata.json').write_text(json.dumps(metadata))
        with self.assertRaises(ValueError):self.grade()
    def test_stale_cleanup_native_error_no_queue_or_duplicate_terminal_rejected(self):
        original=copy.deepcopy(self.records)
        for field,value in [('cleanup_complete',False),('native_status',9),('queue_ns',0),('input_tokens',1)]:
            self.records=copy.deepcopy(original)
            for r in self.records:
                if r.get('native_called'):r[field]=value
            self.write_records()
            with self.assertRaises(ValueError):self.grade()
        self.records=original+[original[-1]];self.write_records()
        with self.assertRaises(ValueError):self.grade()
    def test_queued_cancel_must_not_execute_and_counters_must_reconcile(self):
        for r in self.records:
            if not r.get('native_called'):r['native_called']=True
        self.write_records()
        with self.assertRaises(ValueError):self.grade()
        for key in ['ifn_serving_jobs_admitted_total','ifn_serving_jobs_total{outcome="provider"}',
                    'ifn_http_observation_dropped_total']:
            m=metrics();m[key]=1
            with self.assertRaises(ValueError):q.invariants(m)
    def test_resource_growth_and_missing_measured_repetitions_rejected(self):
        for field,amount in [('rss_mib',257),('vram_mib',65),('descriptors',5),('threads',1)]:
            report=copy.deepcopy(self.report);report['checkpoints']=[dict(report['checkpoints'][0]),dict(report['checkpoints'][0])]
            report['checkpoints'][-1][field]+=amount
            with self.assertRaises(ValueError):self.grade(report)
        report=copy.deepcopy(self.report);report['repetitions']=2
        with self.assertRaises(ValueError):self.grade(report)


class Endurance(unittest.TestCase):
    prefix_cache=True
    setUp=Mixed.setUp
    tearDown=Mixed.tearDown
    grade=Mixed.grade
    write_records=Mixed.write_records

    def test_complete_prefix_and_slow_reader_receipts(self):
        for block in q.schedule_blocks(5090,4,True):
            self.assertEqual(block[-1]['action'],'prefix_reuse')
            self.assertEqual(len(block),7)
        result=self.grade();self.assertTrue(result['passed'])
        self.assertEqual(result['measured_actions']['prefix_reuse'],1)
        self.assertEqual(result['measured_actions']['slow_reader'],1)

    def test_short_duration_restart_missing_cache_and_reader_pause_rejected(self):
        for mutate in [lambda r:r.update(measured_seconds=59),lambda r:r.update(server_loads=2),
            lambda r:r['samples'][0].update(rss_mib=float('nan')),
            lambda r:next(e for e in r['episodes'] if e['action']=='slow_reader').update(reader_pause_seconds=0),
            lambda r:r['final_metrics'].update(ifn_serving_jobs_retired_total=0)]:
            report=copy.deepcopy(self.report);mutate(report)
            with self.assertRaises((ValueError,KeyError)):self.grade(report)
        for label in ('cache-cold','cache-warm','cache-changed','cache-replay'):
            report=copy.deepcopy(self.report)
            item=next(i for e in report['episodes'] for i in e['responses'] if i['label']==label)
            item['cache_after']['ifn_serving_prefix_reused_tokens_total']=1 if label=='cache-cold' else 0
            with self.assertRaises(ValueError):self.grade(report)

    def test_changed_suffix_must_return_its_own_record(self):
        item=next(i for e in self.report['episodes'] for i in e['responses'] if i['label']=='cache-changed')
        p=self.root/item['trace']/'response.txt';v=json.loads(p.read_text())
        v['choices'][0]['message']['tool_calls'][0]['function']['arguments']='{"id":"ORDER-A-935"}'
        p.write_text(json.dumps(v))
        with self.assertRaises(ValueError):self.grade()

    def test_incremental_log_partial_lines_and_truncation(self):
        path=self.root/'incremental.log';v=dict(type='request',event='admitted',request_id='one')
        path.write_text(json.dumps(v)+'\n'+json.dumps(v)[:20]);log=q.AdmissionLog(path)
        self.assertEqual(log.read(),[v]);self.assertEqual(log.read(),[])
        with path.open('a') as f:f.write(json.dumps(v)[20:]+'\n')
        self.assertEqual(log.read(),[v]);path.write_text('')
        with self.assertRaises(ValueError):log.read()


if __name__=='__main__':unittest.main()
