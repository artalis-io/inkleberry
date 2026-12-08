#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Fixed-membership HTTP endurance; no model, numerical or scheduler implementation."""
import concurrent.futures
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import threading
import time
from cohort_soak import Sampler, validate_wire
from qualify_http import Client, reset, resource_sample, summary
from qualify_long_tools import SPEC, decode_response, validate_turn
from qualify_mixed_http import count_request, check_resources, response_identity
from run_mma_long import CASES

ACTIONS=('solo','pair','tools','cancel','slow_reader','deadline')
PROFILE='grouped-mma-mtp1-v1'
RECORD='ORDER-A-935'
VALUE='cobalt-river-4371'


def block(seed,cycle):
    actions=list(ACTIONS);random.Random((seed<<32)+cycle).shuffle(actions)
    return actions


def idle(metrics):
    for key in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs',
                'ifn_http_retained_responses','ifn_http_observation_dropped_total',
                'ifn_http_incomplete_generations_total','ifn_http_output_limits_total',
                'ifn_serving_refill_enabled','ifn_serving_prefill_slices_enabled','ifn_serving_prefix_cache_enabled'):
        if metrics[key]:raise ValueError('Nonzero idle/error/mode metric: '+key)
    if metrics['ifn_serving_ready']!=1 or metrics['ifn_serving_throughput_enabled']!=1:
        raise ValueError('Worker not ready in fixed throughput mode')
    if metrics['ifn_serving_jobs_admitted_total']!=metrics['ifn_serving_jobs_retired_total']:
        raise ValueError('Unretired work')
    for reason in ('provider','notification','rejected','backpressure','shutdown'):
        if metrics[f'ifn_serving_jobs_total{{outcome="{reason}"}}']:raise ValueError('Unexpected outcome: '+reason)


def capture(client,body,path,gate=None,pause=0):
    """Retain complete JSON/SSE receipts; never retry a partially accepted request."""
    path=Path(path);path.with_suffix('.request.json').write_text(json.dumps(body,sort_keys=True)+'\n')
    started=time.monotonic();connection=client.open(body)
    try:
        response=connection.getresponse();headers={k.lower():v for k,v in response.getheaders()}
        if response.status!=200 or headers.get('x-inkleberry-execution-profile')!=client.execution_profile:
            raise ValueError('Ordinary request rejected or profile changed')
        if pause:time.sleep(pause)
        frames=[];size=0;events=0
        if body.get('stream'):
            while True:
                line=response.readline()
                if not line:break
                frames.append(line);size+=len(line)
                if size>16*1024*1024:raise ValueError('Unbounded response')
                if line.startswith(b'data: ') and line[6:].strip()!=b'[DONE]':
                    event=json.loads(line[6:])
                    if any(c.get('delta',{}).get('content') or c.get('delta',{}).get('tool_calls') for c in event.get('choices',[])):
                        events+=1
                        if gate is not None and events==128:gate.set()
            wire=b''.join(frames).decode()
        else:
            data=response.read(16*1024*1024+1)
            if len(data)>16*1024*1024:raise ValueError('Unbounded response')
            wire=data.decode()
        path.write_text(wire)
        path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=response.status,
            headers={k:v for k,v in headers.items() if k in ('x-request-id','content-type','x-inkleberry-execution-profile')},
            seconds=time.monotonic()-started,pause_seconds=pause))+'\n')
        response_identity(wire,bool(body.get('stream')))
        message,finish,usage=decode_response(response.status,headers,wire,bool(body.get('stream')))
        return dict(message=message,finish=finish,usage=usage,request_id=headers['x-request-id'])
    except BaseException as error:
        partial=b''.join(frames) if 'frames' in locals() else b''
        if isinstance(error,http.client.IncompleteRead):partial+=error.partial
        if not path.exists():path.write_bytes(partial)
        path.with_suffix('.failure.json').write_text(json.dumps(dict(error=type(error).__name__,message=str(error)))+'\n')
        raise
    finally:connection.close()


def receipt(path,counter,model,counted,profile):
    path=Path(path);body=json.loads(path.with_suffix('.request.json').read_text())
    metadata=json.loads(path.with_suffix('.metadata.json').read_text());wire=path.read_text()
    if type(metadata.get('seconds')) not in (int,float) or not math.isfinite(metadata['seconds']) or metadata['seconds']<0:
        raise ValueError('Invalid response timing')
    if metadata['headers'].get('x-inkleberry-execution-profile')!=profile:raise ValueError('Profile drift')
    shape=json.dumps(body,sort_keys=True)
    if shape not in counted:counted[shape]=count_request(counter,model,body,path.with_suffix('.count.json'))
    message,finish,usage=decode_response(metadata['status'],metadata['headers'],wire,bool(body.get('stream')))
    if usage['prompt_tokens']!=counted[shape]:raise ValueError('Usage differs from canonical count')
    return metadata['headers']['x-request-id'],response_identity(wire,bool(body.get('stream'))),message,finish,usage,metadata


def grade(output,counter,model,report,terminals):
    output=Path(output);counted={};ids=set();completions=set();latencies={};hours={}
    if (type(report.get('server_loads')) is not int or type(report.get('seed')) is not int or not 0<=report['seed']<=0xffffffff or
        type(report.get('requested_seconds')) is not int or not 0<=report['requested_seconds']<=72000 or
        type(report.get('measured_seconds')) not in (int,float) or not math.isfinite(report['measured_seconds']) or
        report.get('mode')!='fixed' or report.get('profile')!=PROFILE or report.get('server_loads')!=1 or
        type(report.get('cycles')) is not int or report['cycles']<1 or
        report['measured_seconds']<report['requested_seconds']):raise ValueError('Incomplete duration/mode/worker')
    if len(report['checkpoints'])!=report['cycles']+1:raise ValueError('Missing cycle checkpoints')
    expected=[(c,a) for c in range(report['cycles']+1) for a in block(report['seed'],c)]
    if [(e['cycle'],e['action']) for e in report['episodes']]!=expected:raise ValueError('Incomplete seeded coverage')
    def ordinary(label,relative,tool_turn=None):
        identity,completion,message,finish,usage,meta=receipt(output/relative,counter,model,counted,PROFILE)
        if identity in ids or completion in completions:raise ValueError('Duplicate request/completion')
        ids.add(identity);completions.add(completion)
        native=terminals[identity]
        if (native['event']!='finished' or native['outcome']!='completed' or not native['native_called'] or
            not native['cleanup_complete'] or not native['response_complete'] or native['native_status'] or
            native['close_status'] or native['error_code']!='none'):raise ValueError('Ordinary request failed')
        if native['input_tokens']!=usage['prompt_tokens'] or native['output_tokens']!=usage['completion_tokens']:
            raise ValueError('Native/wire usage mismatch')
        if tool_turn is not None:
            call=validate_turn(message,finish,usage,usage['prompt_tokens'],**({'record_id':RECORD} if tool_turn==0 else {'answer':VALUE}))
            return meta,call,message
        if finish!='stop':raise ValueError('Truncated ordinary result')
        # Reuse the canonical task and strict content checks from the AR harness.
        if bool(json.loads((output/relative).with_suffix('.request.json').read_text()).get('stream')):
            _,_,signature,_=validate_wire(output/relative,counter,model,counted,PROFILE)
        else:
            if (message.get('content') or '').strip()!='ALPHA':raise ValueError('Wrong JSON response')
            signature=dict(sha256=hashlib.sha256((message.get('content') or '').encode()).hexdigest(),finish=finish,usage=usage)
        if signature!=report['baselines'][label]:raise ValueError('Clean baseline drift')
        return meta,None,message
    for label in ('ALPHA','BETA','copy','extraction'):ordinary(label,f'baseline-{label}.sse')
    labels={'solo':['ALPHA'],'pair':['copy','extraction'],'tools':['tool0','BETA','tool1','BETA'],
            'cancel':['extraction'],'slow_reader':['copy','ALPHA'],'deadline':['BETA']}
    injected=set()
    for e in report['episodes']:
        if sorted(label for label,_ in e['responses'])!=sorted(labels[e['action']]):raise ValueError('Missing ordinary response')
        idle(e['after'])
        for reason,action in (('cancelled','cancel'),('deadline','deadline')):
            if e['after'][f'ifn_serving_jobs_total{{outcome="{reason}"}}']-e['before'][f'ifn_serving_jobs_total{{outcome="{reason}"}}']!=int(e['action']==action):
                raise ValueError('Wrong injected outcome count')
        tool_call=None
        for label,relative in e['responses']+[('BETA',e['probe'])]:
            turn=int(label[-1]) if label.startswith('tool') else None
            meta,call,message=ordinary(label,relative,turn)
            if turn==0:tool_call=call
            if turn==1:
                body=json.loads((output/relative).with_suffix('.request.json').read_text())
                if not tool_call or body['messages'][1]['tool_calls']!=[tool_call] or body['messages'][2]['tool_call_id']!=tool_call['id']:
                    raise ValueError('Broken tool-result identity')
            if e['cycle']:
                name=e['action']+'/'+label;latencies.setdefault(name,[]).append(meta['seconds'])
                hours.setdefault(str(int(e['elapsed_seconds']//3600)),{}).setdefault(name,[]).append(meta['seconds'])
        if e['action']=='slow_reader' and e.get('pause_seconds',0)<2:raise ValueError('No reader pause')
        if e['action'] in ('cancel','deadline'):
            identity=e['injection']['request_id'];native=terminals[identity]
            if identity in ids or identity in injected:raise ValueError('Duplicate injected identity')
            injected.add(identity)
            reason='cancelled' if e['action']=='cancel' else 'deadline'
            if (native['outcome']!=reason or not native['native_called'] or not native['cleanup_complete'] or
                native['response_complete'] or native['close_status'] or native['native_status'] not in (0,11) or
                native['error_code'] not in ('none','deadline_exceeded') or not native['output_tokens']):raise ValueError('Injection disposition incorrect')
            wire=(output/e['injection']['wire']).read_text()
            if '[DONE]' in wire or not wire.startswith('data: '):raise ValueError('Injection did not abort active stream')
            path=output/e['injection']['wire'];meta=json.loads(path.with_suffix('.metadata.json').read_text())
            if meta['status']!=200 or meta['headers'].get('x-request-id')!=identity or meta['headers'].get('x-inkleberry-execution-profile')!=PROFILE:
                raise ValueError('Injection metadata mismatch')
            complete=[event for event in wire.split('\n\n')[:-1] if event.startswith('data: ')]
            events=[json.loads(event[6:]) for event in complete]
            if not events or not any(c.get('delta',{}).get('content') for event in events for c in event.get('choices',[])):
                raise ValueError('Injection never produced visible content')
            completion_ids={event.get('id') for event in events}
            if len(completion_ids)!=1:raise ValueError('Mixed injected identity')
            completion=completion_ids.pop()
            if not isinstance(completion,str) or not completion or completion in completions:raise ValueError('Duplicate/invalid injected completion')
            completions.add(completion)
            body=json.loads(path.with_suffix('.request.json').read_text());shape=json.dumps(body,sort_keys=True)
            if shape not in counted:counted[shape]=count_request(counter,model,body,path.with_suffix('.count.json'))
            if native['input_tokens']!=counted[shape]:raise ValueError('Injected input usage mismatch')

            if e['action']=='cancel' and (e['injection'].get('peer_active')!=1 or e['injection'].get('before_cancel_active')!=2):raise ValueError('Missing peer-continuation witness')
    total=report['start_metrics']['ifn_serving_jobs_admitted_total']+len(ids)+len(injected)
    if total!=report['end_metrics']['ifn_serving_jobs_admitted_total'] or total!=report['end_metrics']['ifn_serving_jobs_retired_total']:
        raise ValueError('Unreconciled job inventory')
    if len([v for v in terminals.values() if v['event']=='finished'])!=total:raise ValueError('Missing terminal record')
    for sample in report['checkpoints']:check_resources(sample,report['checkpoints'][0])
    samples=[json.loads(line) for line in (output/'resources.jsonl').read_text().splitlines()]
    if type(report.get('sample_count')) is not int or not samples or len(samples)!=report['sample_count']:raise ValueError('Missing telemetry')
    previous=-1
    for sample in samples:
        for key in ('time_ns','cpu_seconds','rss_mib','descriptors','threads'):
            if type(sample.get(key)) not in (int,float) or not math.isfinite(sample[key]) or sample[key]<0:raise ValueError('Invalid telemetry')
        if sample.get('vram_mib') is not None and (type(sample['vram_mib']) not in (int,float) or not math.isfinite(sample['vram_mib']) or sample['vram_mib']<0):raise ValueError('Invalid device telemetry')
        if sample['time_ns']<previous:raise ValueError('Nonmonotonic telemetry')
        previous=sample['time_ns']
    return dict(passed=True,measured_cycles=report['cycles'],ordinary_responses_verified=len(ids),
        active_cancellations=report['cycles']+1,deadlines=report['cycles']+1,
        latency_seconds={k:summary(v) for k,v in latencies.items()},
        hourly_latency_seconds={h:{k:summary(v) for k,v in cells.items()} for h,cells in hours.items()})


def injected_receipt(path,body,response,started):
    path.with_suffix('.request.json').write_text(json.dumps(body,sort_keys=True)+'\n')
    path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=response.status,
        headers={k.lower():v for k,v in response.getheaders() if k.lower() in
                 ('x-request-id','x-inkleberry-execution-profile','content-type')},
        seconds=time.monotonic()-started))+'\n')


def cancel_active(client,body,peer,folder,output):
    gate=threading.Event();barrier=threading.Barrier(2)
    def partner():barrier.wait(timeout=10);return peer(gate)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future=pool.submit(partner);barrier.wait(timeout=10)
        started=time.monotonic();connection=client.open(body);frames=[]
        try:
            response=connection.getresponse()
            if response.status!=200 or response.getheader('X-Inkleberry-Execution-Profile')!=client.execution_profile:
                raise ValueError('Cancel injection never admitted')
            count=0
            while count<128:
                line=response.readline()
                if not line or b'[DONE]' in line:raise ValueError('Cancel injection missed active decode')
                frames.append(line)
                if line.startswith(b'data: ') and b'"content"' in line:count+=1
            if not gate.wait(60) or future.done():raise ValueError('No live peer at cancellation')
            before=client.snapshot()
            if before['ifn_serving_active_jobs']!=2:raise ValueError('Requests did not share a live cohort')
            identity=response.getheader('X-Request-ID');reset(connection)
            observed=client.wait(lambda m:m['ifn_serving_active_jobs']==1)
            future.result(timeout=90)
            path=folder/'injected.sse';path.write_bytes(b''.join(frames));injected_receipt(path,body,response,started)
            return dict(request_id=identity,wire=str(path.relative_to(output)),
                before_cancel_active=before['ifn_serving_active_jobs'],peer_active=observed['ifn_serving_active_jobs'])
        finally:connection.close()


def run(client,a,pid):
    output=a.output/'soak';output.mkdir();measured=None
    bodies={label:dict(model='inkling-mini',messages=[dict(role='user',content=prompt)],max_tokens=8192,
            temperature=0,stream=True,stream_options=dict(include_usage=True)) for label,prompt in CASES if label in ('copy','extraction')}
    bodies.update(ALPHA=Client.body('ALPHA',True),BETA=Client.body('BETA',True))
    report=dict(mode='fixed',profile=client.execution_profile,seed=a.seed,requested_seconds=a.seconds,
        measured_seconds=0,server_loads=1,cycles=0,episodes=[],baselines={},checkpoints=[],
        start_metrics=client.idle())
    for label,body in bodies.items():
        result=capture(client,body,output/f'baseline-{label}.sse')
        report['baselines'][label]=dict(sha256=hashlib.sha256((result['message'].get('content') or '').encode()).hexdigest(),finish=result['finish'],usage=result['usage'])
    counted={}
    for label in bodies:validate_wire(output/f'baseline-{label}.sse',a.counter,a.model,counted,PROFILE)
    sampler=Sampler(output,pid,a.gpu);sampler.start()
    try:
        for cycle in range(1000000 if a.seconds else a.repetitions+1):
            for action in block(a.seed,cycle):
                folder=output/f'{cycle:05d}-{action}';folder.mkdir()
                e=dict(cycle=cycle,action=action,before=client.idle(),responses=[])
                idle(e['before']);client.record('soak_episode',cycle=cycle,action=action,mode='fixed')
                def save(label,body,gate=None,pause=0):
                    path=folder/(label+'-'+str(len(e['responses']))+'.sse')
                    result=capture(client,body,path,gate,pause)
                    e['responses'].append((label,str(path.relative_to(output))))
                    if not label.startswith('tool'):
                        signature=dict(sha256=hashlib.sha256((result['message'].get('content') or '').encode()).hexdigest(),
                            finish=result['finish'],usage=result['usage'])
                        if signature!=report['baselines'][label]:raise ValueError('Ordinary baseline drift')
                    return result
                def pair(left,right,pause=0):
                    barrier=threading.Barrier(3)
                    def task(label,body,delay):barrier.wait(timeout=10);return save(label,body,pause=delay)
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        futures=[pool.submit(task,left,bodies[left],pause),pool.submit(task,right,bodies[right],0)]
                        barrier.wait(timeout=10)
                        return [f.result(timeout=90) for f in futures]
                if action=='solo':save('ALPHA',Client.body('ALPHA',False))
                elif action=='pair':pair('copy','extraction')
                elif action=='slow_reader':pair('copy','ALPHA',2);e['pause_seconds']=2
                elif action=='tools':
                    messages=[dict(role='user',content='Call lookup_record with id '+RECORD+'.')]
                    for turn in range(2):
                        body=dict(model='inkling-mini',messages=messages,tools=[SPEC],max_tokens=1024,temperature=0,
                            stream=True,stream_options=dict(include_usage=True))
                        barrier=threading.Barrier(3)
                        def tool():barrier.wait(timeout=10);return save('tool'+str(turn),body)
                        def peer():barrier.wait(timeout=10);return save('BETA',bodies['BETA'])
                        with concurrent.futures.ThreadPoolExecutor(2) as pool:
                            first=pool.submit(tool);second=pool.submit(peer);barrier.wait(timeout=10)
                            result=first.result(timeout=90);second.result(timeout=90)
                        expected=count_request(a.counter,a.model,body,folder/f'tool-{turn}-count.json')
                        if not turn:
                            call=validate_turn(result['message'],result['finish'],result['usage'],expected,record_id=RECORD)
                            messages=messages+[result['message'],dict(role='tool',tool_call_id=call['id'],content=json.dumps(dict(value=VALUE))),
                                dict(role='user',content='Return only the value just returned by the tool.')]
                        else:validate_turn(result['message'],result['finish'],result['usage'],expected,answer=VALUE)
                elif action=='cancel':
                    e['injection']=cancel_active(client,bodies['copy'],lambda gate:save('extraction',bodies['extraction'],gate),folder,output)
                else:
                    body=dict(bodies['copy'])
                    if action=='deadline':
                        body['messages']=[dict(role='user',content='Copy all the following records exactly, one per line, in the same order. No title, code fence, commentary, omissions or ellipses.\n'+'\n'.join(f'R{i:03d}|{(i*7919+104729)%1000000:06d}|lane-independent' for i in range(1536)))]
                        tokens=count_request(a.counter,a.model,body,folder/'deadline-count.json')
                        body['max_tokens']=32768-tokens-64
                        if body['max_tokens']<8192:raise ValueError('Insufficient deadline output budget')
                    started=time.monotonic();connection=client.open(body);frames=[]
                    try:
                        response=connection.getresponse()
                        if response.status!=200 or response.getheader('X-Inkleberry-Execution-Profile')!=client.execution_profile:raise ValueError('Injection never admitted')
                        identity=response.getheader('X-Request-ID')
                        try:
                            frames=[response.read()];raise ValueError('Deadline injection finished normally')
                        except http.client.IncompleteRead as error:frames=[error.partial]
                        e['injection']=dict(request_id=identity,wire=str((folder/'injected.sse').relative_to(output)))
                        save('BETA',bodies['BETA'])
                        path=folder/'injected.sse';path.write_bytes(b''.join(frames));injected_receipt(path,body,response,started)
                        if b'\"content\"' not in b''.join(frames):raise ValueError('Deadline did not reach visible decode')
                    finally:connection.close()
                probe_path=folder/'recovery.sse';probe=capture(client,bodies['BETA'],probe_path)
                signature=dict(sha256=hashlib.sha256((probe['message'].get('content') or '').encode()).hexdigest(),finish=probe['finish'],usage=probe['usage'])
                if signature!=report['baselines']['BETA']:raise ValueError('Recovery probe drift')
                e.update(probe=str(probe_path.relative_to(output)),after=client.idle(),elapsed_seconds=0 if measured is None else time.monotonic()-measured)
                idle(e['after'])
                for reason,expected_action in (('cancelled','cancel'),('deadline','deadline')):
                    key=f'ifn_serving_jobs_total{{outcome="{reason}"}}'
                    if e['after'][key]-e['before'][key]!=int(action==expected_action):raise ValueError('Injection disposition mismatch')
                report['episodes'].append(e)
                if sampler.errors:raise ValueError('Telemetry failed: '+str(sampler.errors))
                temporary=output/'progress.tmp';temporary.write_text(json.dumps(dict(cycle=cycle,warmup=cycle==0,
                    action=action,episodes=len(report['episodes']),measured_seconds=e['elapsed_seconds'],pid=pid,mode='fixed'))+'\n');temporary.replace(output/'progress.json')
            report['checkpoints'].append(resource_sample(pid,a.gpu));check_resources(report['checkpoints'][-1],report['checkpoints'][0])
            if measured is None:measured=time.monotonic()
            report.update(cycles=cycle,measured_seconds=time.monotonic()-measured,end_metrics=client.idle())
            if a.seconds and cycle and report['measured_seconds']>=a.seconds:break
        return report
    finally:
        try:sampler.close(report)
        finally:(output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
