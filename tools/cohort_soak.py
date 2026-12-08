#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Seeded B2 mixed episodes inside the existing owned HTTP qualification process."""
import concurrent.futures
from collections import Counter
import http.client
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import threading
import time
from prefill_fairness import exchange, incoming, cancel_pending
from qualify_http import Client, summary, resource_sample
from qualify_long_tools import decode_response
from qualify_mixed_http import count_request, check_resources, response_identity
from run_mma_long import CASES, score

ACTIONS=('short_pair','long_prompt','slot_reuse','pending_cancel','slow_reader','deadline')
PROFILE='grouped-mma-v1'


def block(seed, cycle):
    values=list(ACTIONS)
    random.Random((seed<<32)+cycle).shuffle(values)
    return values


def idle(m):
    for key in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs','ifn_http_retained_responses',
                'ifn_http_observation_dropped_total','ifn_http_incomplete_generations_total','ifn_http_output_limits_total'):
        if m[key]:raise ValueError('Nonzero idle/error metric: '+key)
    if m['ifn_serving_ready']!=1 or m['ifn_serving_prefill_slices_enabled']!=1:
        raise ValueError('Wrong readiness/default prefill mode')
    if m['ifn_serving_jobs_admitted_total']!=m['ifn_serving_jobs_retired_total']:
        raise ValueError('Unretired jobs')
    for reason in ('provider','notification','rejected','backpressure','shutdown'):
        if m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']:raise ValueError('Unexpected outcome: '+reason)


def validate_wire(path, counter, model, counted, profile=PROFILE):
    path=Path(path);body=json.loads(path.with_suffix('.request.json').read_text())
    metadata=json.loads(path.with_suffix('.metadata.json').read_text())
    if metadata['headers'].get('x-inkleberry-execution-profile')!=profile:raise ValueError('Numerical profile changed')
    wire=path.read_text();message,finish,usage=decode_response(metadata['status'],metadata['headers'],wire,True)
    shape=json.dumps(body,sort_keys=True)
    if shape not in counted:counted[shape]=count_request(counter,model,body,path.with_suffix('.count.json'))
    if finish!='stop' or usage['prompt_tokens']!=counted[shape] or not usage['completion_tokens']:
        raise ValueError('Incomplete output or incorrect usage')
    content=message.get('content') or ''
    task=next((n for n,p in CASES if p==body['messages'][0]['content']),None)
    if task in ('copy','extraction'):
        score(task,content.strip(),None)
    else:
        expected='BETA' if body['messages'][0]['content'].endswith('BETA') else 'ALPHA'
        if content.strip()!=expected:raise ValueError('Wrong deterministic response')
    signature=dict(sha256=hashlib.sha256(content.encode()).hexdigest(),usage=usage,finish=finish)
    return metadata['headers']['x-request-id'],response_identity(wire,True),signature,metadata['seconds']


def grade(output,counter,model,report,terminals):
    output=Path(output);cycles=report['cycles'];counted={};ids=set();completions=set();latencies={};hours={}
    if report['server_loads']!=1 or report['measured_seconds']<report['requested_seconds']:
        raise ValueError('Incomplete duration or recreated worker')
    if type(cycles) is not int or cycles<1:raise ValueError('Missing measured cycle')
    expected=[(c,a) for c in range(cycles+1) for a in block(report['seed'],c)]
    if [(e['cycle'],e['action']) for e in report['episodes']]!=expected:
        raise ValueError('Missing/reordered seeded episodes')
    baseline_ids=set()
    for label in ('ALPHA','BETA','anchor','long'):
        identity,completion,signature,_=validate_wire(output/f'baseline-{label}.sse',counter,model,counted)
        if signature!=report['baselines'][label]:raise ValueError('Baseline receipt changed')
        baseline_ids.add(identity)
    expected_labels={'short_pair':['short-0','short-1'],'long_prompt':['anchor','long'],
        'slot_reuse':['anchor','short-0','short-1','short-2'],'pending_cancel':['anchor','anchor'],
        'slow_reader':['anchor','short-0'],'deadline':['short-0']}
    for e in report['episodes']:
        if Counter(label for label,_ in e['responses'])!=Counter(expected_labels[e['action']]):
            raise ValueError('Missing ordinary workload response')

        idle(e['after'])
        for reason in ('cancelled','deadline'):
            delta=e['after'][f'ifn_serving_jobs_total{{outcome="{reason}"}}']-e['before'][f'ifn_serving_jobs_total{{outcome="{reason}"}}']
            if delta!=int(e['action']==('pending_cancel' if reason=='cancelled' else 'deadline')):
                raise ValueError('Wrong injected outcome count')
        if not e.get('probe'):raise ValueError('Missing recovery probe')
        for label,relative in e['responses']+[('recovery',e['probe'])]:
            identity,completion,signature,seconds=validate_wire(output/relative,counter,model,counted)
            if identity in ids or completion in completions:raise ValueError('Reused request/completion identity')
            ids.add(identity);completions.add(completion)
            native=terminals[identity]
            if native['outcome']!='completed' or not native['cleanup_complete'] or not native['response_complete'] or not native['native_called'] or native['native_status'] or native['close_status']:
                raise ValueError('Ordinary request did not complete cleanly')
            if native['input_tokens']!=signature['usage']['prompt_tokens'] or native['output_tokens']!=signature['usage']['completion_tokens']:
                raise ValueError('Wire/native usage disagreement')
            baseline=report['baselines'][label if label in ('anchor','long') else 'BETA' if label=='recovery' else 'ALPHA']
            if signature!=baseline:raise ValueError('Clean baseline drift')
            if e['cycle']:
                name=e['action']+'/'+label;latencies.setdefault(name,[]).append(seconds)
                hours.setdefault(str(int(e['elapsed_seconds']//3600)),{}).setdefault(name,[]).append(seconds)
        if e['action']=='pending_cancel':
            if len(e['pending'])!=1 or not 1<=e['pending'][0]['completed_slices_before_disconnect'] or e['pending'][0]['completed_slices_before_disconnect']*2048>=report['long_tokens']:
                raise ValueError('Missing partial prompt work')
        if e['action']=='slow_reader' and e.get('pause_seconds',0)<2:raise ValueError('Missing reader pause')
        if e['action']=='deadline':
            native=terminals[e['deadline_id']]
            wire=(output/e['deadline_wire']).read_text()
            if not e.get('deadline_truncated') or '[DONE]' in wire or not wire.startswith('data: '):
                raise ValueError('Deadline stream did not abort')
            if native['outcome']!='deadline' or native['response_complete'] or native['error_code'] not in ('none','deadline_exceeded') or not native['cleanup_complete'] or not native['native_called'] or not native['output_tokens']:
                raise ValueError('Deadline not enforced')
    cancelled=[v for v in terminals.values() if v.get('input_tokens')==report['long_tokens'] and v.get('outcome')=='cancelled']
    if len(cancelled)!=cycles+1 or any(v.get('output_tokens')!=0 for v in cancelled):
        raise ValueError('Pending cancellations generated tokens or lost accounting')
    for sample in report['checkpoints']:check_resources(sample,report['checkpoints'][0])
    expected_jobs=6+21*(cycles+1)
    if len([v for v in terminals.values() if v['event']=='finished'])!=expected_jobs:
        raise ValueError('Unexpected job inventory')
    samples=[json.loads(line) for line in (output/'resources.jsonl').read_text().splitlines()]
    if len(samples)!=report['sample_count'] or not samples:raise ValueError('Missing telemetry')
    previous=-1
    for sample in samples:
        for key in ('rss_mib','descriptors','threads','cpu_seconds','time_ns'):
            if type(sample.get(key)) not in (int,float) or not math.isfinite(sample[key]) or sample[key]<0:
                raise ValueError('Invalid telemetry')
        if sample['time_ns']<previous:raise ValueError('Nonmonotonic telemetry')
        previous=sample['time_ns']
    return dict(passed=True,measured_cycles=cycles,ordinary_responses_verified=len(ids),
                pending_cancellations=len(cancelled),deadlines=cycles+1,
                latency_seconds={k:summary(v) for k,v in latencies.items()},
                hourly_latency_seconds={h:{k:summary(v) for k,v in cells.items()} for h,cells in hours.items()})


class Sampler:
    """Shared qualification telemetry; owns only its thread and output file."""
    def __init__(self,output,pid,gpu):
        self.output,self.pid,self.gpu=Path(output),pid,gpu
        self.stop=threading.Event();self.errors=[];self.sample_count=0;self.peaks={}
        self.thread=threading.Thread(target=self._monitor)
    def start(self):self.thread.start()
    def close(self,report):
        self.stop.set();self.thread.join(timeout=20)
        report.update(sample_count=self.sample_count,sampled_peaks=self.peaks)
        if self.thread.is_alive() or self.errors:raise ValueError('Sampler failed or retained: '+str(self.errors))
    def _monitor(self):
        try:self._sample()
        except Exception as error:self.errors.append(str(error))
    def _sample(self):
        with (self.output/'resources.jsonl').open('x') as log:
            while not self.stop.is_set():
                try:
                    sample=resource_sample(self.pid,self.gpu)
                    import subprocess
                    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
                    if any(line.split(',')[0].strip()==self.gpu and line.split(',')[1].strip()!=str(self.pid) for line in apps.splitlines()):
                        raise ValueError('Foreign GPU process appeared')
                    for key in ('rss_mib','descriptors','threads','cpu_seconds','time_ns'):
                        if not math.isfinite(sample[key]) or sample[key]<0:raise ValueError('Invalid telemetry')
                        self.peaks[key]=max(self.peaks.get(key,0),sample[key])
                    log.write(json.dumps(sample)+'\n');log.flush();self.sample_count+=1
                except Exception as error:self.errors.append(str(error));return
                self.stop.wait(.5)


def run(client,a,pid):
    output=a.output/'soak';output.mkdir();started=time.monotonic();measured=None
    anchor=dict(model='inkling-mini',messages=[dict(role='user',content=next(p for n,p in CASES if n=='copy'))],
                max_tokens=8192,temperature=0,stream=True,stream_options=dict(include_usage=True))
    long,actual=incoming(a.counter,a.model,16384,output/'long-input.json')
    report=dict(seed=a.seed,requested_seconds=a.seconds,measured_seconds=0,server_loads=1,
                cycles=0,episodes=[],checkpoints=[],baselines={},long_tokens=actual)
    for label,body in [('ALPHA',Client.body('ALPHA',True)),('BETA',Client.body('BETA',True)),('anchor',anchor),('long',long)]:
        report['baselines'][label]=exchange(client,body,output/f'baseline-{label}.sse')['signature']
    sampler=Sampler(output,pid,a.gpu);sampler.start();errors=sampler.errors
    try:
        for cycle in range(1000000 if a.seconds else a.repetitions+1):
            for action in block(a.seed,cycle):
                folder=output/f'{cycle:05d}-{action}';folder.mkdir()
                e=dict(cycle=cycle,action=action,before=client.idle(),responses=[])
                client.record('soak_episode',cycle=cycle,action=action)
                def capture(label,body,gate=None):
                    path=folder/(label+'.sse');result=exchange(client,body,path,gate)
                    e['responses'].append((label,str(path.relative_to(output))))
                    if result['signature']!=report['baselines'][label if label in ('anchor','long') else 'ALPHA']:
                        raise ValueError('Ordinary baseline drift')
                    return result
                if action=='short_pair':
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        futures=[pool.submit(capture,'short-'+str(i),Client.body('ALPHA',True)) for i in range(2)]
                        for f in futures:f.result(timeout=30)
                elif action in ('long_prompt','slot_reuse'):
                    gate=threading.Event()
                    with concurrent.futures.ThreadPoolExecutor(1) as pool:
                        peer=pool.submit(capture,'anchor',anchor,gate)
                        if not gate.wait(60):raise ValueError('No live anchor')
                        for i in range(1 if action=='long_prompt' else 3):capture('long' if action=='long_prompt' else 'short-'+str(i),long if action=='long_prompt' else Client.body('ALPHA',True))
                        if peer.done():raise ValueError('Peer completed before overlap')
                        peer.result(timeout=60)
                elif action=='pending_cancel':
                    e['pending']=cancel_pending(client,a.counter,a.model,folder/'pending',1)
                    # The helper independently validates its peer; retain its two
                    # ordinary streams as authoritative receipts for regrading.
                    for name in ('anchor-solo','anchor-0'):
                        e['responses'].append(('anchor',str((folder/'pending'/(name+'.sse')).relative_to(output))))
                elif action=='slow_reader':
                    conn=client.open(anchor)
                    try:
                        conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,65536)
                        response=conn.getresponse();headers={k.lower():v for k,v in response.getheaders()}
                        with concurrent.futures.ThreadPoolExecutor(1) as pool:
                            peer=pool.submit(capture,'short-0',Client.body('ALPHA',True))
                            start=time.monotonic();time.sleep(2);e['pause_seconds']=time.monotonic()-start
                            peer.result(timeout=30)
                        wire=response.read().decode();path=folder/'anchor.sse';path.write_text(wire)
                        path.with_suffix('.request.json').write_text(json.dumps(anchor))
                        path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=response.status,headers=headers,seconds=time.monotonic()-start)))
                        e['responses'].append(('anchor',str(path.relative_to(output))))
                    finally:conn.close()
                else:
                    request=dict(model='inkling-mini',messages=[dict(role='user',content='Copy all the following records exactly, one per line, in the same order. No title, code fence, commentary, omissions or ellipses.\n'+'\n'.join(f'R{i:03d}|{(i*7919+104729)%1000000:06d}|lane-independent' for i in range(768)))],max_tokens=8192,temperature=0,stream=True)
                    conn=client.open(request)
                    try:
                        response=conn.getresponse();e['deadline_id']=response.getheader('X-Request-ID')
                        with concurrent.futures.ThreadPoolExecutor(1) as pool:
                            peer=pool.submit(capture,'short-0',Client.body('ALPHA',True))
                            try:
                                wire=response.read().decode();e['deadline_truncated']=False
                            except http.client.IncompleteRead as error:
                                wire=error.partial.decode();e['deadline_truncated']=True
                            path=folder/'deadline.txt';path.write_text(wire)
                            e['deadline_wire']=str(path.relative_to(output))
                            peer.result(timeout=30)
                        if not e['deadline_truncated'] or '[DONE]' in wire:raise ValueError('Expected deadline stream abort missing')
                    finally:conn.close()
                result=exchange(client,Client.body('BETA',True),folder/'recovery.sse')
                if result['signature']!=report['baselines']['BETA']:raise ValueError('Recovery probe drift')
                e.update(probe=str((folder/'recovery.sse').relative_to(output)),after=client.idle(),elapsed_seconds=0 if measured is None else time.monotonic()-measured)
                idle(e['after']);report['episodes'].append(e)
                if errors:raise ValueError('Telemetry failed: '+errors[0])
                temporary=output/'progress.tmp'
                temporary.write_text(json.dumps(dict(cycle=cycle,warmup=cycle==0,action=action,episodes=len(report['episodes']),measured_seconds=e['elapsed_seconds'],pid=pid))+'\n')
                temporary.replace(output/'progress.json')
            report['checkpoints'].append(resource_sample(pid,a.gpu));check_resources(report['checkpoints'][-1],report['checkpoints'][0])
            if measured is None:measured=time.monotonic()
            report.update(cycles=cycle,measured_seconds=time.monotonic()-measured)
            if a.seconds and cycle and report['measured_seconds']>=a.seconds:break
        return report
    finally:
        try:sampler.close(report)
        finally:(output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
