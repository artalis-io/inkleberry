#!/usr/bin/env python3
"""Seeded mixed native HTTP qualification; owned process, public protocols only."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_context import listening_port
from qualify_http import Client, reset, resource_sample, summary, device_memory_growth
from qualify_long_tools import (body, calibrate, decode_response, server_launch,
                               tool_count, validate_turn, artifact_identities)

ROOT=Path(__file__).resolve().parents[1]
ACTIONS=('long_short','tool_short','active_reset','decode_reset','queued_reset')


def schedule_blocks(seed,repetitions,prefix_cache=False):
    rng=random.Random(seed)
    for repetition in range(repetitions+1):
        block=list(ACTIONS)+(['slow_reader'] if prefix_cache else [])
        rng.shuffle(block)
        # Compare resource checkpoints after identical populated-cache work.
        if prefix_cache:block.append('prefix_reuse')
        yield [dict(action=a,repetition=repetition,warmup=repetition==0) for a in block]


def schedule(seed,repetitions,prefix_cache=False):
    return [entry for block in schedule_blocks(seed,repetitions,prefix_cache) for entry in block]


class AdmissionLog:
    """Read appended complete records once; keep a partial trailing line."""
    def __init__(self,path):self.path=path;self.offset=0;self.partial=b''
    def read(self):
        if self.path.stat().st_size<self.offset:raise ValueError('Lifecycle log truncated')
        with self.path.open('rb') as f:
            f.seek(self.offset);data=self.partial+f.read();self.offset=f.tell()
        lines=data.split(b'\n');self.partial=lines.pop()
        return [v for line in lines if line.startswith(b'{')
                for v in [json.loads(line)] if v.get('type')=='request']




def response_identity(payload,stream):
    chunks=([json.loads(line[6:]) for line in payload.splitlines() if line.startswith('data: ') and line[6:].strip()!='[DONE]']
            if stream else [json.loads(payload)])
    ids={c.get('id') for c in chunks}
    if len(ids)!=1 or not isinstance(next(iter(ids)),str) or not next(iter(ids)):
        raise ValueError('Missing or mixed completion identity')
    return ids.pop()


def count_request(counter,model,request,path):
    if request.get('tools'):
        return tool_count(counter,model,request,path)
    # The ordinary counter intentionally takes user text, whereas --tools takes
    # complete JSON. Do not invent a second chat template or silently count a
    # multi-message request with the single-user helper.
    messages=request.get('messages',[])
    if len(messages)!=1 or messages[0].get('role')!='user' or not isinstance(messages[0].get('content'),str):
        raise ValueError('Ordinary counter requires one text user message')
    path.write_text(json.dumps(request))
    text=path.with_suffix('.txt');text.write_text(messages[0]['content'])
    return int(subprocess.check_output([str(counter),str(model/'tokenizer.json'),str(text)],text=True,timeout=30))


def invariants(metrics):
    for name in ['ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs',
                 'ifn_http_retained_responses','ifn_http_observation_dropped_total',
                 'ifn_http_incomplete_generations_total','ifn_http_output_limits_total']:
        if metrics[name]!=0:raise ValueError('Nonzero idle/error gauge: '+name)
    if metrics['ifn_serving_ready']!=1:raise ValueError('Worker not ready')
    retired=metrics['ifn_serving_jobs_retired_total']
    if metrics['ifn_serving_jobs_admitted_total']!=retired:raise ValueError('Unretired jobs')
    if sum(v for k,v in metrics.items() if k.startswith('ifn_serving_jobs_total{'))!=retired:
        raise ValueError('Outcome accounting mismatch')
    for reason in ['deadline','backpressure','shutdown','provider','notification','rejected']:
        if metrics[f'ifn_serving_jobs_total{{outcome="{reason}"}}']!=0:
            raise ValueError('Unexpected admitted job outcome: '+reason)


def check_resources(sample,base):
    growth=device_memory_growth(sample,base)
    if sample['rss_mib']-base['rss_mib']>256 or (growth is not None and growth>64):
        raise ValueError('Steady-state memory growth')
    if sample['descriptors']>base['descriptors']+4 or sample['threads']>base['threads']:
        raise ValueError('Steady-state descriptor/thread growth')


def request_records(path):
    records=[]
    for line in path.read_text().splitlines(keepends=True):
        if not line.endswith('\n') or not line.startswith('{'):continue
        value=json.loads(line)
        if value.get('type')=='request':records.append(value)
    return records


def observations(path):
    records=request_records(path)
    final={}
    for value in records:
        if value['event'] not in ('finished','rejected'):continue
        key=value['request_id']
        if key in final:raise ValueError('Duplicate terminal observation')
        if value['event']=='finished' and not value['cleanup_complete']:
            raise ValueError('Incomplete native cleanup')
        final[key]=value
    return final


def grade(output,counter,model,report):
    """Re-read wire receipts and lifecycle records, not just client success flags."""
    if [{k:e[k] for k in ('action','repetition','warmup')} for e in report['episodes']]!=schedule(report['seed'],report['repetitions'],report.get('prefix_cache',False)):
        raise ValueError('Missing or reordered workload episodes')
    if report.get('exit_status')!=0:raise ValueError('Unclean server shutdown')
    if len(report['checkpoints'])!=report['repetitions']+1 or not report['samples']:
        raise ValueError('Incomplete resource telemetry')
    final=observations(output/'server.stderr.log');ids=set();completions=set();queues=[];first_outputs=[]
    actions=list(ACTIONS)+(['prefix_reuse','slow_reader'] if report.get('prefix_cache') else [])
    measured={a:0 for a in actions};latencies={};cancelled_queued=0;counted={};windows={}
    if report.get('seconds',0):
        if not math.isfinite(report.get('measured_seconds',-1)) or report['measured_seconds']<report['seconds']:
            raise ValueError('Requested endurance duration not completed')
        if report.get('server_loads')!=1:raise ValueError('Endurance worker recreated')
    for episode in report['episodes']:
        action=episode['action'];before=episode['before'];after=episode['after'];invariants(after)
        delta=after['ifn_serving_jobs_total{outcome="cancelled"}']-before['ifn_serving_jobs_total{outcome="cancelled"}']
        required=2 if action=='queued_reset' else int(action in ('active_reset','decode_reset','prefix_reuse'))
        if delta!=required:raise ValueError('Wrong cancellation disposition/count')
        injected=episode.get('cancelled',[])
        if len(injected)!=required or sum(c['queued'] for c in injected)!=int(action=='queued_reset'):
            raise ValueError('Missing cancellation identities')
        for item in injected:
            identity=json.loads((output/item['trace']/'admission.json').read_text())['request_id']
            if identity in ids:raise ValueError('Reused cancellation identity')
            ids.add(identity);native=final[identity]
            if native['event']!='finished' or native['outcome'] not in ('cancelled','disconnected'):
                raise ValueError('Wrong injected failure disposition')
            if item['queued']:
                if native['native_called']:raise ValueError('Queued cancellation executed native work')
                cancelled_queued+=1
        rejected=after['ifn_http_errors_total{status="429"}']-before['ifn_http_errors_total{status="429"}']
        if rejected!=int(action=='long_short'):raise ValueError('Saturation was not isolated')
        labels=(['cache-cold','cache-warm','cache-changed','cache-replay','recovery'] if action=='prefix_reuse' else
            ([('long-tool' if action=='long_short' else 'slow-tool' if action=='slow_reader' else 'tool-result')] if action in ('long_short','tool_short','slow_reader') else [])+['queued-short','recovery'])
        if action=='slow_reader' and (not math.isfinite(episode.get('reader_pause_seconds',-1)) or episode['reader_pause_seconds']<2):
            raise ValueError('Slow reader did not pause')
        if [i['label'] for i in episode['responses']]!=labels:raise ValueError('Missing ordinary response')
        for item in episode['responses']:
            folder=output/item['trace'];request=json.loads((folder/'request.json').read_text())
            shape=json.dumps(request,sort_keys=True)
            if shape not in counted:counted[shape]=count_request(counter,model,request,folder/'grade-count.json')
            tokens=counted[shape]
            metadata=json.loads((folder/'metadata.json').read_text())
            payload=(folder/'response.txt').read_text()
            message,finish,usage=decode_response(metadata['status'],metadata['headers'],payload,request.get('stream',False))
            completion=response_identity(payload,request.get('stream',False))
            if completion in completions:raise ValueError('Reused completion identity')
            completions.add(completion)
            expected=(dict(record_id='ORDER-B-935' if item['label']=='cache-changed' else 'ORDER-A-935') if item['label'] in ('long-tool','slow-tool') or item['label'].startswith('cache-') else
                dict(answer='cobalt-river-4371') if item['label']=='tool-result' else
                dict(answer='ALPHA' if item['label']=='queued-short' else 'BETA'))
            validate_turn(message,finish,usage,tokens,**expected)
            if item['label'].startswith('cache-'):
                before_cache,after_cache=item['cache_before'],item['cache_after']
                invariants(before_cache);invariants(after_cache)
                reused=after_cache['ifn_serving_prefix_reused_tokens_total']-before_cache['ifn_serving_prefix_reused_tokens_total']
                hits=after_cache['ifn_serving_prefix_reuse_requests_total']-before_cache['ifn_serving_prefix_reuse_requests_total']
                if (after_cache['ifn_serving_prefix_cache_enabled']!=1 or not 0<=reused<=tokens or hits!=int(reused>0) or
                    (item['label']=='cache-cold' and reused) or (item['label']!='cache-cold' and not reused)):
                    raise ValueError('Cold/warm/changed prefix contract failed')
                if after_cache['ifn_serving_jobs_retired_total']-before_cache['ifn_serving_jobs_retired_total']!=1:
                    raise ValueError('Unattributed cache work')
            if (item['label'] in ('long-tool','slow-tool','tool-result') or item['label'].startswith('cache-')) and tokens<(16368 if item['label']=='tool-result' else 32752):
                raise ValueError('No real long prefill')
            if item['label'] in ('queued-short','recovery'):
                baseline=report['baselines'][expected['answer']]
                if dict(content=message['content'],usage=usage)!=baseline:raise ValueError('Clean baseline drift')
            identity=metadata['headers']['x-request-id']
            if identity!=json.loads((folder/'admission.json').read_text())['request_id']:
                raise ValueError('Admission/response identity mismatch')
            if identity in ids:raise ValueError('Reused HTTP identity')
            ids.add(identity);native=final[identity]
            if (native['outcome']!='completed' or not native['native_called'] or not native['response_complete'] or
                native['input_tokens']!=tokens or native['output_tokens']!=usage['completion_tokens']):
                raise ValueError('Response/lifecycle mismatch')
            if native['native_status'] or native['close_status']:raise ValueError('Native error')
            if not episode['warmup'] and native.get('first_output_ns') is not None:
                first_outputs.append(native['first_output_ns']/1e9)
            if item['label']=='queued-short':
                if native['queue_ns']<=0:raise ValueError('No real queue wait')
                if not episode['warmup']:queues.append(native['queue_ns'])
            if not episode['warmup']:
                name=action+'/'+item['label'];latencies.setdefault(name,[]).append(metadata['elapsed_ns']/1e9)
                hour=str(int(episode.get('since_warmup_seconds',0)//3600))
                windows.setdefault(hour,{}).setdefault(name,[]).append(metadata['elapsed_ns']/1e9)
        if not episode['warmup']:measured[action]+=1
    if any(n!=report['repetitions'] for n in measured.values()):raise ValueError('Incomplete measured matrix')
    if cancelled_queued!=report['repetitions']+1:raise ValueError('Queued cancellation reached native execution')
    for sample in report['checkpoints']:check_resources(sample,report['checkpoints'][0])
    if not queues:raise ValueError('No queued work verified')
    if report.get('prefix_cache'):
        for sample in report['samples']+report['checkpoints']:
            for k in ('rss_mib','descriptors','threads'):
                if type(sample.get(k)) not in (int,float) or not math.isfinite(sample[k]) or sample[k]<0:
                    raise ValueError('Invalid endurance telemetry')
            if sample.get('vram_mib') is not None and (not math.isfinite(sample['vram_mib']) or sample['vram_mib']<0):
                raise ValueError('Invalid device telemetry')
        m=report['final_metrics'];invariants(m)
        # Three initial baseline/tool-history jobs are additional to the episodes.
        expected_jobs=sum(len(e['responses'])+len(e['cancelled']) for e in report['episodes'])+3
        if m['ifn_serving_jobs_retired_total']!=expected_jobs or sum(e['event']=='finished' for e in final.values())!=expected_jobs:
            raise ValueError('Endurance job inventory differs')
    return dict(passed=True,measured_actions=measured,queue_seconds=summary([x/1e9 for x in queues]),
                latency_seconds={k:summary(v) for k,v in latencies.items()},
                hourly_latency_seconds={h:{k:summary(v) for k,v in cells.items()} for h,cells in windows.items()},
                first_output_seconds=summary(first_outputs),responses_verified=sum(len(e['responses']) for e in report['episodes']),
                queued_cancellations_without_native=cancelled_queued)


def interrupt_request():
    return dict(model='inkling-mini',messages=[dict(role='user',content=
        'Count upward from 1 to 10000. Write every integer, one per line, without skipping or summarizing.')],
        max_tokens=4096,temperature=0,stream=True,stream_options=dict(include_usage=True))


class Workload:
    def __init__(self,client,args):
        self.client,self.args=client,args;self.pending=[];self.sequence=0;self.prepared={}
        self.log=AdmissionLog(args.output/'server.stderr.log')

    def prepare(self,request):
        key=json.dumps(request,sort_keys=True)
        if key not in self.prepared:
            if self.pending:raise ValueError('Precount requests before starting contended work')
            self.prepared[key]=count_request(self.args.counter,self.args.model,request,
                self.args.output/f'prepared-{len(self.prepared):03d}.json')
        return self.prepared[key]

    def submit(self,request,label):
        tokens=self.prepare(request)
        self.sequence+=1;folder=self.args.output/f'request-{self.sequence:04d}';folder.mkdir()
        (folder/'request.json').write_text(json.dumps(request))
        self.log.read()
        started=time.monotonic_ns();connection=self.client.open(request)
        item=dict(connection=connection,folder=folder,request=request,tokens=tokens,started=started,label=label)
        self.pending.append(item)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            current={r['request_id'] for r in self.log.read() if r['event'] in ('admitted','rejected')}
            if current:
                if len(current)!=1:raise ValueError('Ambiguous owned request admission')
                item['request_id']=current.pop()
                (folder/'admission.json').write_text(json.dumps(dict(request_id=item['request_id'])))
                return item
            time.sleep(.005)
        raise ValueError('Missing request admission observation')

    def finish(self,item,expected,queued=False):
        response=item.get('response') or item['connection'].getresponse();headers={k.lower():v for k,v in response.getheaders()}
        payload=response.read().decode();elapsed=time.monotonic_ns()-item['started']
        (item['folder']/'response.txt').write_text(payload)
        (item['folder']/'metadata.json').write_text(json.dumps(dict(status=response.status,headers={
            k:v for k,v in headers.items() if k in ('x-request-id','content-type')},elapsed_ns=elapsed)))
        message,finish,usage=decode_response(response.status,headers,payload,item['request'].get('stream',False))
        validate_turn(message,finish,usage,item['tokens'],**expected)
        response_identity(payload,item['request'].get('stream',False))
        self.close(item)
        return dict(trace=item['folder'].name,label=item['label'],expected=expected,queued=queued),message

    def close(self,item):
        reset(item['connection'])
        if item in self.pending:self.pending.remove(item)

    def active(self):return self.client.wait(lambda m:m['ifn_serving_active_jobs']==1)
    def queued(self):return self.client.wait(lambda m:m['ifn_serving_active_jobs']==1 and m['ifn_serving_queued_jobs']==1)

    def visible(self,item):
        response=item['connection'].getresponse()
        if response.status!=200:raise ValueError('Injected stream failed to start')
        item['response']=response
        while True:
            line=response.readline()
            if not line:raise ValueError('Injected stream ended before content')
            if not line.startswith(b'data: '):continue
            frame=line[6:].strip()
            if frame==b'[DONE]':raise ValueError('Injected stream completed before content')
            value=json.loads(frame)
            if any(c.get('delta',{}).get('content') for c in value.get('choices',[])):return

    def episode(self,entry,long_messages,tool_history):
        e=dict(entry,before=self.client.idle(),responses=[],cancelled=[]);action=entry['action']
        def finish(item,expected,queued=False):
            record,message=self.finish(item,expected,queued);e['responses'].append(record);return message
        short=Client.body('ALPHA',True)
        if action=='prefix_reuse':
            primary=self.submit(interrupt_request(),'injected-active');self.visible(primary);self.close(primary)
            primary['response'].close();e['cancelled'].append(dict(trace=primary['folder'].name,queued=False));self.client.idle()
            changed=copy.deepcopy(long_messages)
            changed[-1]['content']=changed[-1]['content'].replace('ORDER-A-935','ORDER-B-935')
            for label,messages,stream in [('cache-cold',long_messages,False),('cache-warm',long_messages,True),
                ('cache-changed',changed,False),('cache-replay',long_messages,True)]:
                before=self.client.idle();item=self.submit(body(messages,stream),label)
                finish(item,dict(record_id='ORDER-B-935' if label=='cache-changed' else 'ORDER-A-935'))
                e['responses'][-1].update(cache_before=before,cache_after=self.client.idle())
        elif action in ('long_short','tool_short','slow_reader'):
            messages=copy.deepcopy(tool_history if action=='tool_short' else long_messages)
            stream=action=='slow_reader' or entry['repetition']%2==0
            primary=self.submit(body(messages,stream),'long-tool' if action=='long_short' else 'slow-tool' if action=='slow_reader' else 'tool-result')
            self.active()
            if action=='slow_reader':primary['connection'].sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4096)
            survivor=self.submit(short,'queued-short');self.queued()
            if action=='slow_reader':
                primary['response']=primary['connection'].getresponse()
                paused=time.monotonic();time.sleep(2)
                e['reader_pause_seconds']=time.monotonic()-paused
            if action=='long_short':
                status,_=self.client.read(Client.body('BETA'))
                if status!=429:raise ValueError('Expected principal saturation HTTP 429')
            finish(primary,dict(record_id='ORDER-A-935') if action!='tool_short' else dict(answer='cobalt-river-4371'))
            finish(survivor,dict(answer='ALPHA'),True)
        else:
            request=body(copy.deepcopy(long_messages),True) if action=='active_reset' else interrupt_request()
            primary=self.submit(request,'injected-active')
            self.active()
            if action!='active_reset':self.visible(primary)
            if action=='queued_reset':
                removed=self.submit(Client.body('BETA'),'injected-queued');self.queued();self.close(removed)
                e['cancelled'].append(dict(trace=removed['folder'].name,queued=True))
                self.client.wait(lambda m:m['ifn_serving_active_jobs']==1 and m['ifn_serving_queued_jobs']==0)
            survivor=self.submit(short,'queued-short');self.queued()
            self.close(primary)
            e['cancelled'].append(dict(trace=primary['folder'].name,queued=False))
            if 'response' in primary:primary['response'].close()
            finish(survivor,dict(answer='ALPHA'),True)
        self.client.idle()
        probe=self.submit(Client.body('BETA',True),'recovery')
        finish(probe,dict(answer='BETA'))
        e['after']=self.client.idle();invariants(e['after']);return e


def campaign(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
    source=verify(ROOT,a.source_revision,a.source_manifest)
    identities=artifact_identities(a)
    command,env=server_launch(a,secrets.token_hex(32))
    if a.prefix_cache:
        env.update(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB=str(a.host_budget_mib))
    # Fix the existing production contract explicitly; inherited deployment knobs
    # must not silently change the qualification's queue/deadline policy.
    env.update(INKLEBERRY_SERVE_PER_PRINCIPAL='2',INKLEBERRY_SERVE_QUEUED='8',
        INKLEBERRY_SERVE_RETAINED='16',INKLEBERRY_SERVE_QUEUE_MS='30000',
        INKLEBERRY_SERVE_DEADLINE_MS='120000',INKLEBERRY_SERVE_STALL_MS='5000')
    for p in [Path(command[0]),a.output/'bundle/lib/libinkleberry_backend.so.1']:identities[str(p)]=digest(p)
    manifest=dict(source=source,artifacts=identities,command=command,gpu=a.gpu,seed=a.seed,repetitions=a.repetitions,
        warmup_cycles=1,context_tokens=65536,long_target=33024 if a.prefix_cache else 32768,tool_target=16384,
        profile=a.profile,cache_reuse='verified-principal' if a.prefix_cache else 'disabled by HTTP policy',host_budget_mib=a.host_budget_mib,seconds=a.seconds,sampling_interval_seconds=.5,
        cancellation_phase='HTTP activation/content observed; exact native phase not inferred',
        queue_ms=30000,deadline_ms=120000,per_principal=2)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(passed=False,seed=a.seed,repetitions=a.repetitions,episodes=[],samples=[],checkpoints=[],server_loads=1,baselines={},prefix_cache=a.prefix_cache,seconds=a.seconds)
    process=None;drain=None;sampler=None;stop=threading.Event();failures=[];work=None;started=time.monotonic()
    def sample():
        while not stop.is_set():
            try:
                report['samples'].append(resource_sample(process.pid,a.gpu))
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
                if any(line.split(',')[0].strip()==a.gpu and line.split(',')[1].strip()!=str(process.pid) for line in apps.splitlines()):
                    raise ValueError('Foreign GPU process appeared')
            except Exception as error:failures.append(str(error));return
            stop.wait(.5)
    try:
        with (a.output/'server.stderr.log').open('x') as stderr, (a.output/'history.jsonl').open('x') as history:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,env=env)
            if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No native listen event')
            port=listening_port(process.stdout.readline())
            def discard():
                for _ in process.stdout:pass
            drain=threading.Thread(target=discard);drain.start()
            key=Path(env['INKLEBERRY_API_KEY_FILE']).read_text().strip()
            client=Client(port,key,history);client.idle();work=Workload(client,a)
            # Clean-session semantic probes are repeated after every disruption.
            for name in ['ALPHA','BETA']:
                item=work.submit(Client.body(name,True),'baseline-'+name)
                work.finish(item,dict(answer=name))
                raw=(item['folder']/'response.txt').read_text()
                metadata=json.loads((item['folder']/'metadata.json').read_text())
                message,_,usage=decode_response(200,metadata['headers'],raw,True)
                report['baselines'][name]=dict(content=message['content'],usage=usage)
            rng=random.Random(a.seed);dense=''.join(rng.choice('0123456789ABCDEF') for _ in range(60000))
            # Keep the changed record after the existing 32K checkpoint, not inside it.
            long_messages,_=calibrate(a.counter,a.model,33024 if a.prefix_cache else 32768,dense,a.output/'calibrate-long.json')
            tool_messages,_=calibrate(a.counter,a.model,16384,dense,a.output/'calibrate-tool.json')
            item=work.submit(body(tool_messages,False),'tool-history')
            _,call_message=work.finish(item,dict(record_id='ORDER-A-935'))
            tool_history=tool_messages+[call_message,dict(role='tool',tool_call_id=call_message['tool_calls'][0]['id'],
                content=json.dumps(dict(value='cobalt-river-4371'))),dict(role='user',content='Return only the value just returned by the tool.')]
            # Tokenizer subprocesses must not consume the overlap window. Count
            # every immutable request shape before contention, and independently
            # recount actual wire requests after the campaign.
            changed=copy.deepcopy(long_messages)
            changed[-1]['content']=changed[-1]['content'].replace('ORDER-A-935','ORDER-B-935')
            for request in [body(changed,False),Client.body('ALPHA',True),Client.body('BETA'),Client.body('BETA',True),interrupt_request()]+[
                body(messages,stream) for messages in [long_messages,tool_history] for stream in [False,True]]:
                work.prepare(request)
            sampler=threading.Thread(target=sample);sampler.start()
            measured_start=None
            for block in schedule_blocks(a.seed,1000000 if a.seconds else a.repetitions,a.prefix_cache):
                for entry in block:
                    if process.poll() is not None:raise ValueError('Worker exited unexpectedly')
                    client.record('episode',**entry)
                    episode=work.episode(entry,long_messages,tool_history)
                    episode['since_warmup_seconds']=0 if measured_start is None else time.monotonic()-measured_start
                    report['episodes'].append(episode)
                    if failures:raise ValueError('Telemetry failed: '+failures[0])
                report['checkpoints'].append(resource_sample(process.pid,a.gpu))
                check_resources(report['checkpoints'][-1],report['checkpoints'][0])
                if measured_start is None:measured_start=time.monotonic()
                report['repetitions']=entry['repetition'];report['measured_seconds']=time.monotonic()-measured_start
                progress=dict(completed=len(report['episodes']),repetition=entry['repetition'],
                    measured_seconds=report['measured_seconds'],resources=report['checkpoints'][-1])
                (a.output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
                print(json.dumps(progress),flush=True)
                if a.seconds and entry['repetition'] and report['measured_seconds']>=a.seconds:break
            if a.seconds and report['measured_seconds']<a.seconds:raise ValueError('Endurance cycle bound reached')
            report['final_metrics']=client.idle();stop.set();sampler.join(timeout=20)
            if sampler.is_alive() or failures:raise ValueError('Telemetry did not finish cleanly')
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=45):raise ValueError('Owned server failed clean shutdown')
        for path,identity in identities.items():
            if digest(Path(path))!=identity:raise ValueError('Qualification artifact changed')
        if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
        report['exit_status']=process.returncode
        report['grade']=grade(a.output,a.counter,a.model,report);report['passed']=True
    except BaseException as error:
        report['failure']=str(error);raise
    finally:
        if work:
            for item in list(work.pending):
                work.close(item)
                if 'response' in item:item['response'].close()
        stop.set()
        if sampler:sampler.join(timeout=20)
        if process and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=45)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
        if drain:drain.join(timeout=5)
        if process and process.stdout:process.stdout.close()
        (a.output/'api-key').unlink(missing_ok=True)
        report.update(exit_status=None if process is None else process.returncode,elapsed_seconds=time.monotonic()-started)
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['server','provider','counter','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True)
    p.add_argument('--profile',choices=['ar','fixed','adaptive'],default='ar')
    p.add_argument('--source-manifest',type=Path);p.add_argument('--seed',type=int,default=5090)
    p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--prefix-cache',action='store_true')
    p.add_argument('--host-budget-mib',type=int,default=2048)
    p.add_argument('--seconds',type=int,default=0,help='Measured duration after warmup; complete cycles, at most 20 hours')
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if not 0<=a.seed<=0xffffffff or not 1<=a.repetitions<=100 or not 0<=a.seconds<=72000 or not 1<=a.host_budget_mib<=1048576:
        p.error('Invalid seed/repetition/duration/budget bounds')
    if a.seconds and not a.prefix_cache:p.error('Endurance requires explicit --prefix-cache')
    for name in ['server','provider','counter','model']:setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    if sys.platform!='linux' or not a.gpu.startswith('GPU-'):p.error('Native Linux and explicit GPU UUID required')
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),
        sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    (a.output/'command.json').write_text(json.dumps(command)+'\n')
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,
        INKLEBERRY_TEST_TIMEOUT_SECONDS=str(a.seconds+1800),INKLEBERRY_TEST_LONG_RUN='1'),timeout=a.seconds+1830)
    if result.returncode:
        if not (a.output/'summary.json').exists():
            (a.output/'summary.json').write_text(json.dumps(dict(passed=False,failure='Guarded execution failed'))+'\n')
        raise SystemExit(result.returncode)


if __name__=='__main__':main()
