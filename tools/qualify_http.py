#!/usr/bin/env python3
"""Replayable persistent HTTP qualification. One loaded model, no caller-forced cache/session resets.

Uses public HTTP only; supervisor owns the entire test process group. No production
endpoint, service restart, credentials file, or remote worker replacement is used.
"""
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import secrets
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ('collected', 'stream', 'concurrent', 'reject', 'unauthorized',
           'disconnect_before_headers', 'disconnect_stream', 'queued_disconnect')
PREFIX = 'Repeat exactly the identifier after the colon, without punctuation or explanation: '


def metrics(text):
    result = {}
    for line in text.splitlines():
        if not line or line.startswith('#'): continue
        key, value = line.rsplit(' ', 1)
        number = float(value)
        if key in result or not math.isfinite(number) or number < 0:
            raise ValueError('Invalid metric sample: ' + key)
        result[key] = number
    return result


def summary(values):
    if not values: return dict(count=0)
    ordered = sorted(values)
    return dict(count=len(values), minimum=ordered[0], maximum=ordered[-1],
                p50=ordered[(len(ordered)-1)//2],
                p95=ordered[math.ceil(len(ordered)*.95)-1],
                p99=ordered[math.ceil(len(ordered)*.99)-1])


class Client:
    def __init__(self, port, key, history=None, execution_profile=None):
        self.port, self.key, self.history = port, key, history
        self.execution_profile = execution_profile
        self.lock = threading.Lock()
        self.requests = 0

    def record(self, event, **values):
        if self.history:
            with self.lock:
                self.history.write(json.dumps(dict(event=event, time_ns=time.monotonic_ns(), **values))+'\n')
                self.history.flush()

    def open(self, body=None, path='/v1/chat/completions', key=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        headers = {'Authorization': 'Bearer ' + (self.key if key is None else key)}
        if body is not None: headers['Content-Type'] = 'application/json'
        data = None if body is None else json.dumps(body)
        with self.lock:
            self.requests += 1
            c.ifn_sequence = self.requests
        self.record('submit', sequence=c.ifn_sequence, path=path,
                    body_sha256=None if data is None else hashlib.sha256(data.encode()).hexdigest())
        c.request('GET' if body is None else 'POST', path, data, headers)
        return c

    def read(self, body=None, path='/v1/chat/completions', key=None):
        c = self.open(body, path, key)
        try:
            r = c.getresponse()
            data = r.read()
            self.record('response', sequence=c.ifn_sequence, status=r.status)
            return r.status, data
        finally:
            c.close()

    def snapshot(self):
        status, body = self.read(path='/metrics')
        if status != 200: raise ValueError('Metrics unavailable')
        return metrics(body.decode())

    def idle(self):
        return self.wait(lambda m: not m['ifn_serving_retained_jobs'] and
                         not m['ifn_serving_active_jobs'] and not m['ifn_serving_queued_jobs'] and
                         not m['ifn_http_retained_responses'])

    def wait(self, predicate):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            m = self.snapshot()
            if predicate(m): return m
            time.sleep(.005)
        raise ValueError('Expected serving state not reached')

    @staticmethod
    def body(probe, stream=False):
        return dict(model='inkling-mini', messages=[dict(role='user', content=PREFIX+probe)],
                    max_tokens=64, temperature=0, stream=stream,
                    **(dict(stream_options=dict(include_usage=True)) if stream else {}))

    def probe(self, name, stream=False):
        started = time.monotonic()
        c = self.open(self.body(name, stream))
        first = None
        try:
            r = c.getresponse()
            if r.status != 200: raise ValueError('Uninjected probe failed: HTTP '+str(r.status))
            if self.execution_profile and r.getheader('X-Inkleberry-Execution-Profile') != self.execution_profile:
                raise ValueError('Unexpected numerical execution profile')
            if stream:
                chunks, done = [], 0
                while True:
                    line = r.readline()
                    if not line: break
                    if not line.startswith(b'data: '): continue
                    if done: raise ValueError('Data after stream terminal')
                    if line[6:].strip() == b'[DONE]': done += 1; continue
                    chunk = json.loads(line[6:]); chunks.append(chunk)
                    if first is None and chunk['choices'] and chunk['choices'][0]['delta'].get('content'):
                        first = time.monotonic() - started
                if done != 1 or sum(bool(c['choices'] and c['choices'][0]['finish_reason']) for c in chunks) != 1:
                    raise ValueError('Truncated or duplicated stream terminal')
                if len({c['id'] for c in chunks})!=1: raise ValueError('Mixed response identities')
                text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks if c['choices'])
                usage = chunks[-1]['usage']
                finish = next(c['choices'][0]['finish_reason'] for c in chunks
                              if c['choices'] and c['choices'][0]['finish_reason'])
            else:
                value = json.loads(r.read()); choice = value['choices'][0]
                text, usage, finish = choice['message']['content'], value['usage'], choice['finish_reason']
            if text.strip() != name or finish != 'stop':
                raise ValueError('Probe semantic failure: ' + name)
            self.record('generation', sequence=c.ifn_sequence, status=r.status,
                        server_id=chunks[0]['id'] if stream else value['id'])
            signature = dict(sha256=hashlib.sha256(text.encode()).hexdigest(), usage=usage, finish=finish)
            return signature, time.monotonic()-started, first
        finally:
            c.close()


def reset(connection):
    if connection.sock:
        connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    connection.close()



def device_sample(text,meminfo=None):
    parts=[p.strip() for p in text.strip().split(',')]
    if len(parts)!=5:raise ValueError('Malformed device telemetry')
    name,memory=parts[:2]
    result=dict(gpu_name=name)
    if memory.isdigit():
        result.update(gpu_memory_kind='dedicated',vram_mib=int(memory))
    elif name=='NVIDIA GB10' and memory in ('N/A','[N/A]'):
        if meminfo is None:raise ValueError('GB10 system-memory telemetry required')
        values={}
        for line in meminfo.splitlines():
            fields=line.split()
            if fields and fields[0] in ('MemTotal:','MemAvailable:'):
                if len(fields)!=3 or fields[2]!='kB' or not fields[1].isdigit():
                    raise ValueError('Malformed system-memory measurement')
                values[fields[0][:-1]]=int(fields[1])/1024
        total,available=values.get('MemTotal',0),values.get('MemAvailable',-1)
        if not 8192<=available<=total:raise ValueError('GB10 memory headroom below 8 GiB or unavailable')
        result.update(gpu_memory_kind='unified',vram_mib=None,
                      system_memory_total_mib=total,system_memory_available_mib=available)
    else:raise ValueError('Device memory telemetry unavailable')
    for key,value in zip(['gpu_utilization_percent','gpu_power_watts','gpu_temperature_c'],parts[2:]):
        if value in ('N/A','[N/A]'):result[key]=None;continue
        number=float(value)
        if not math.isfinite(number) or number<0:raise ValueError('Invalid device telemetry')
        result[key]=number
    return result


def device_memory_growth(sample,baseline):
    """None means unmeasured, never zero: GB10 has no per-device allocation counter."""
    kinds=[x.get('gpu_memory_kind','dedicated') for x in (sample,baseline)]
    if kinds==['unified','unified']:
        for x in (sample,baseline):
            available=x.get('system_memory_available_mib')
            if x.get('gpu_name')!='NVIDIA GB10' or x.get('vram_mib') is not None or not isinstance(available,(int,float)) or not math.isfinite(available) or available<8192:
                raise ValueError('Incomplete unified-memory telemetry')
        return None
    if kinds!=['dedicated','dedicated']:raise ValueError('Device memory measurement kind changed')
    values=[x.get('vram_mib') for x in (sample,baseline)]
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in values):
        raise ValueError('Numeric device memory required')
    return values[0]-values[1]


def resource_sample(pid, gpu):
    proc = Path('/proc')/str(pid)
    sample = dict(time_ns=time.monotonic_ns())
    if proc.is_dir():
        values = dict(line.split(':', 1) for line in (proc/'status').read_text().splitlines() if ':' in line)
        stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
        sample['cpu_seconds']=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK')
        sample.update(rss_mib=int(values['VmRSS'].split()[0])/1024,
                      descriptors=len(list((proc/'fd').iterdir())), threads=int(values['Threads']))
    else:
        # Controller CPU fixture only; Linux native qualification requires /proc.
        sample['rss_mib'] = int(subprocess.check_output(['ps','-p',str(pid),'-o','rss='], text=True))/1024
    if gpu:
        value = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,memory.used,utilization.gpu,power.draw,temperature.gpu',
                                        '--format=csv,noheader,nounits'],text=True,timeout=15).strip()
        meminfo=Path('/proc/meminfo').read_text() if value.startswith('NVIDIA GB10,') else None
        sample.update(device_sample(value,meminfo))
    return sample


def campaign(args):
    if args.fixture:
        # Reference-free checks intentionally omit docs/release material. Attest
        # the CPU fixture's explicit inputs, never claim full native provenance.
        inputs = ['tools/qualify_http.py', 'test/serving_http_host.c', 'test/serving_provider.h',
                  'include/serving/ifn_serving.h', 'src/serving/core.c',
                  'src/serving/http/server.c', 'src/serving/transports/keel/transport.c']
        source = dict(mode='cpu-fixture-input-hashes', source_files={p:digest(ROOT/p) for p in inputs})
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu:
            raise ValueError('Native child must run under the explicit idle-GPU guard')
        source = verify(ROOT,args.source_revision,args.source_manifest)
    command = [str(args.server)] if args.fixture else [str(args.server), str(args.model), str(args.provider), '0', args.profile]
    manifest = dict(format_version=1, source=source, command=command, server_sha256=digest(args.server),
                    seed=args.seed, steps=args.steps, warmup=args.warmup, gpu=args.gpu,
                    profile=args.profile, cache_reuse='disabled', fixture=args.fixture,
                    limits=dict(checkpoint_every=args.checkpoint_every,timeout_seconds=args.timeout_seconds,
                                rss_growth_mib=args.max_rss_growth_mib,vram_growth_mib=args.max_vram_growth_mib))
    if not args.fixture:
        manifest['provider_sha256'] = digest(args.provider)
        manifest['model_sha256'] = {name: digest(args.model/name) for name in
            ['tokenizer.json','model-00001-of-00001.safetensors'] + ([] if args.profile=='ar' else ['mtp.safetensors'])}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report = dict(passed=False, seed=args.seed, history='history.jsonl', server_loads=1,
                  actions={}, latencies={}, samples=[])
    key = 'test-key' if args.fixture else secrets.token_hex(32)
    process = None
    drain = None
    latency = {name: [] for name in ['ALPHA','BETA']}
    first_output = {name: [] for name in latency}
    failure = None
    started=time.monotonic()
    try:
        with (args.output/'server.stderr.log').open('x') as stderr, (args.output/'history.jsonl').open('x') as history:
            process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,
                                       env=dict(os.environ,INKLEBERRY_API_KEY=key))
            if not select.select([process.stdout],[],[],180)[0]: raise ValueError('No listening event')
            line = process.stdout.readline()
            port = int(line) if args.fixture else json.loads(line)['port']
            # Drain fixture diagnostics so a long run cannot block on stdout capacity.
            def discard():
                for _ in process.stdout: pass
            drain = threading.Thread(target=discard,daemon=True)
            drain.start()
            client = Client(port,key,history)
            baseline = {name:client.probe(name)[0] for name in ['ALPHA','BETA']}
            client.idle()
            report['pid'], report['baseline'] = process.pid, baseline
            rng = random.Random(args.seed); schedule = []
            while len(schedule) < args.steps + args.warmup:
                block=list(ACTIONS); rng.shuffle(block); schedule.extend(block)
            measured = Counter()
            for index,action in enumerate(schedule[:args.steps+args.warmup]):
                name = ['ALPHA','BETA'][index % 2]
                entry = dict(index=index,action=action,probe=name,warmup=index<args.warmup)
                client.record('action', **entry)
                if process.poll() is not None: raise ValueError('Loaded worker exited unexpectedly')
                if action in ('collected','stream'):
                    signature,elapsed,first = client.probe(name, action=='stream')
                    if signature != baseline[name]: raise ValueError('Deterministic response/usage drift')
                elif action == 'concurrent':
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        responses=list(pool.map(lambda n:client.probe(n),['ALPHA','BETA']))
                    for n,response in zip(['ALPHA','BETA'],responses):
                        if response[0] != baseline[n]: raise ValueError('Concurrent request contamination')
                elif action in ('reject','unauthorized'):
                    body = client.body(name)
                    if action=='reject':
                        if args.fixture: body['messages'][0]['content']='reject-native'
                        else: body['max_tokens']=2**63
                    status,_=client.read(body,key='wrong-key' if action=='unauthorized' else None)
                    if status != (401 if action=='unauthorized' else 400):
                        raise ValueError('Injected rejection had wrong disposition: '+str(status))
                else:
                    body=client.body(name, True)
                    body['max_tokens']=64 if action=='disconnect_before_headers' else 4096
                    body['messages'][0]['content']=('delay:400' if args.fixture else
                        'Read this context, then say OK: '+'alpha '*4096) if action=='disconnect_before_headers' else (
                        'qual-long' if args.fixture else 'Count upward from 1 to 10000. Write every integer, one per line, without skipping or summarizing.')
                    c=client.open(body)
                    response=None
                    try:
                        if action=='disconnect_before_headers':
                            client.wait(lambda m:m['ifn_serving_active_jobs']==1)
                        else:
                            response=c.getresponse()
                            if response.status!=200 or not response.readline().startswith(b'data: '):
                                raise ValueError('Injected stream never started')
                            if action=='queued_disconnect':
                                queued=client.open(client.body(name))
                                try:
                                    client.wait(lambda m:m['ifn_serving_queued_jobs']==1)
                                    if client.read(client.body(name))[0]!=429:
                                        raise ValueError('Principal saturation not enforced')
                                finally: reset(queued)
                        reset(c)
                    finally:
                        reset(c)
                        if response: response.close()
                # Retained capacity includes draining/cancelled work. Wait for its bounded
                # retirement; do not retry a failed ordinary recovery request.
                client.idle()
                # An ordinary recovery request must succeed, not merely fail explicitly.
                signature,elapsed,first=client.probe(name, True)
                if signature!=baseline[name]: raise ValueError('Post-disruption probe drift')
                m=client.idle()
                if not m['ifn_serving_ready'] or m['ifn_serving_jobs_admitted_total']!=m['ifn_serving_jobs_retired_total']:
                    raise ValueError('Readiness/retirement invariant failed')
                outcomes=sum(v for k,v in m.items() if k.startswith('ifn_serving_jobs_total{'))
                if outcomes!=m['ifn_serving_jobs_retired_total']: raise ValueError('Outcome accounting drift')
                if index>=args.warmup:
                    measured[action]+=1; latency[name].append(elapsed)
                    if first is not None:first_output[name].append(first)
                if index==args.warmup-1 or (index>=args.warmup and (index-args.warmup+1)%args.checkpoint_every==0) or index==args.steps+args.warmup-1:
                    sample=resource_sample(process.pid,args.gpu if not args.fixture else None)
                    sample.update(index=index,metrics=m,latency_by_probe={n:summary(latency[n][-args.checkpoint_every:]) for n in latency}); report['samples'].append(sample)
                    base=report['samples'][0]
                    if sample['rss_mib']-base['rss_mib']>args.max_rss_growth_mib:
                        raise ValueError('Steady-state host memory growth exceeded threshold')
                    if 'vram_mib' in sample:
                        growth=device_memory_growth(sample,base)
                        if growth is not None and growth>args.max_vram_growth_mib:
                            raise ValueError('Steady-state device memory growth exceeded threshold')
                    if sample.get('descriptors',0)>base.get('descriptors',0)+4 or sample.get('threads',0)>base.get('threads',0):
                        raise ValueError('Descriptor/thread growth detected')
                    print(json.dumps(dict(checkpoint=index,retired=m['ifn_serving_jobs_retired_total'],rss_mib=sample['rss_mib'])),flush=True)
            if set(measured)!=set(ACTIONS): raise ValueError('Campaign did not exercise every workload')
            report['actions']=dict(measured)
            report['final_metrics']=m
            report['http_requests'] = client.requests
            report['latencies']={name:dict(recovery_seconds=summary(latency[name]),first_visible_sse_seconds=summary(first_output[name])) for name in latency}
            if digest(args.server)!=manifest['server_sha256']: raise ValueError('Server changed during campaign')
            if not args.fixture and (verify(ROOT,args.source_revision,args.source_manifest)!=source or digest(args.provider)!=manifest['provider_sha256']):
                raise ValueError('Source/provider changed during campaign')
            if not args.fixture and any(digest(args.model/name)!=value for name,value in manifest['model_sha256'].items()):
                raise ValueError('Model artifacts changed during campaign')
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=45); drain.join(timeout=5)
            if process.returncode: raise ValueError('Unclean provider shutdown: '+str(process.returncode))
            report['passed']=True
    except BaseException as error:
        failure=error; report['failure']=str(error)[:2000]
    finally:
        if process:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try: process.wait(timeout=45)
                except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=15)
            if drain: drain.join(timeout=5)
            if process.stdout: process.stdout.close()
        report['elapsed_seconds']=time.monotonic()-started
        (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],seed=args.seed,report=str(args.output/'summary.json'))))
    if failure: raise failure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--warmup',type=int,default=8)
    parser.add_argument('--seed',type=int,default=5090)
    parser.add_argument('--checkpoint-every',type=int,default=16)
    parser.add_argument('--max-rss-growth-mib',type=float,default=256)
    parser.add_argument('--max-vram-growth-mib',type=float,default=64)
    parser.add_argument('--timeout-seconds',type=int,default=1800)
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--provider',type=Path)
    parser.add_argument('--profile',choices=['ar','fixed','adaptive'],default='ar')
    parser.add_argument('--gpu')
    parser.add_argument('--source-revision')
    parser.add_argument('--source-manifest',type=Path)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not 0<=args.seed<=0xffffffff or not 16<=args.steps<=1000000 or not 8<=args.warmup<=10000 or not 1<=args.checkpoint_every<=10000 or not 1<=args.timeout_seconds<=80000:
        parser.error('Invalid campaign bounds')
    if any(not math.isfinite(v) or v<0 for v in [args.max_rss_growth_mib,args.max_vram_growth_mib]):
        parser.error('Invalid resource growth threshold')
    args.server=args.server.resolve(strict=True); args.output=args.output.resolve()
    if not args.fixture:
        if sys.platform!='linux' or not args.gpu or not args.gpu.startswith('GPU-') or not args.model or not args.provider or not args.source_revision:
            parser.error('Native qualification requires Linux, explicit GPU, model/provider and exact source identity')
        args.model=args.model.resolve(strict=True); args.provider=args.provider.resolve(strict=True)
    if args.child:
        campaign(args); return
    args.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    env=dict(os.environ)
    if not args.fixture:
        env.update(INKLEBERRY_TEST_GPU_UUID=args.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS=str(args.timeout_seconds),INKLEBERRY_TEST_LONG_RUN='1')
        command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(args.provider.parent),*command]
    (args.output/'command.json').write_text(json.dumps(command)+'\n')
    try:
        result=run(command,env=env,timeout=args.timeout_seconds+30)
        if result.returncode: raise ValueError('Qualification exited '+str(result.returncode))
    except BaseException as error:
        if not (args.output/'summary.json').exists():
            (args.output/'summary.json').write_text(json.dumps(dict(passed=False,failure=str(error),seed=args.seed))+'\n')
        raise


if __name__=='__main__': main()
