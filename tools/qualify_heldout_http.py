#!/usr/bin/env python3
"""Frozen native-task parity through one owned NVFP4 HTTP/SSE worker (epoll only)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import select
import signal
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from precision_tradeoff import KINDS, TARGETS, PINNED, REFERENCE_CODE, validate, quality, code_check
from qualify_context import listening_port
from qualify_http import Client, reset, resource_sample, device_memory_growth, summary
from qualify_long_tools import decode_response, server_launch, artifact_identities
from qualify_mixed_http import invariants, observations, request_records, response_identity

ROOT=Path(__file__).resolve().parents[1]


def epoll_archive(path):
    members=subprocess.check_output(['ar','t',str(path)],text=True,timeout=30).splitlines()
    events=[m for m in members if m.startswith('event_') and m.endswith('.o') and m not in ('event_ctx.o','event_dispatch.o')]
    if events!=['event_epoll.o']:raise ValueError('Qualification requires the epoll archive')


def frozen_inputs(a):
    manifest=json.loads((a.cases/'manifest.json').read_text())
    capture=json.loads(a.native_capture.read_text())
    if capture.get('completed') is not True:raise ValueError('Incomplete native baseline')
    validate(capture['rows'],manifest,'nvfp4')
    expected=dict(context_tokens=65536,maximum_new_tokens=1536,kv='fp8',graphs=True,mtp=False,
                  temperature=0,top_p=.95,seed=0,warmups=1,repetitions=5)
    if any(type(manifest.get(k)) is not type(v) or manifest[k]!=v for k,v in expected.items()):
        raise ValueError('Frozen workload configuration differs')
    cases={};native={}
    for kind in KINDS:
        for target in TARGETS:
            key=kind,target;chosen=[c for c in manifest['cases'] if (c['kind'],c['target'])==key]
            if len(chosen)!=1:raise ValueError('Missing or duplicate frozen case')
            c=chosen[0];name=f'{kind}-{target}.txt'
            if c['file']!=name or digest(a.cases/name)!=c['sha256']:raise ValueError('Frozen prompt changed')
            ids=json.loads(subprocess.check_output([str(a.counter),str(a.model/'tokenizer.json'),str(a.cases/name),'--ids'],text=True,timeout=30))
            from compare_phase_reference import ids_hash
            if len(ids)!=c['prompt_tokens'] or ids_hash(ids)!=c['input_sha256']:raise ValueError('Frozen tokenization changed')
            rows=[r for r in capture['rows'] if (r['kind'],r['target'])==key]
            if len({(r['content_sha256'],r['generated_tokens'],r['finish']) for r in rows})!=1 or rows[0]['finish']!=1:
                raise ValueError('Native baseline is not repeatable/EOS-complete')
            cases[key]=dict(c,text=(a.cases/name).read_text());native[key]=rows[0]
    if len(manifest['cases'])!=12:raise ValueError('Unexpected frozen workload')
    return manifest,cases,native


def schedule(seed):
    rng=random.Random(seed);result=[]
    for repetition in range(6):
        cases=[(k,t) for k in KINDS for t in TARGETS];rng.shuffle(cases)
        for kind,target in cases:
            streams=[False,True];rng.shuffle(streams)
            result.extend(dict(kind=kind,target=target,run=repetition,warmup=repetition==0,stream=s) for s in streams)
    return result


def body(case,stream):
    return dict(model='inkling-mini',messages=[dict(role='user',content=case['text'])],
                max_tokens=1536,temperature=0,top_p=.95,seed=0,stream=stream,
                **(dict(stream_options=dict(include_usage=True)) if stream else {}))


def exchange(client,request,folder):
    folder.mkdir();(folder/'request.json').write_text(json.dumps(request)+'\n')
    started=time.monotonic_ns();connection=client.open(request)
    try:
        response=connection.getresponse();payload=response.read(2*1024*1024+1)
        if len(payload)>2*1024*1024:raise ValueError('Wire response exceeds capture limit')
        headers={k.lower():v for k,v in response.getheaders() if k.lower() in ('x-request-id','content-type')}
        metadata=dict(status=response.status,headers=headers,elapsed_ns=time.monotonic_ns()-started)
        (folder/'response.txt').write_bytes(payload)
        (folder/'metadata.json').write_text(json.dumps(metadata)+'\n')
        return decode_response(response.status,headers,payload.decode(),request.get('stream',False))
    finally:connection.close()


def receipt(folder,request):
    if json.loads((folder/'request.json').read_text())!=request:raise ValueError('Wire request/configuration changed')
    meta=json.loads((folder/'metadata.json').read_text());payload=(folder/'response.txt').read_text()
    message,finish,usage=decode_response(meta['status'],meta['headers'],payload,request.get('stream',False))
    completion=response_identity(payload,request.get('stream',False))
    if (not isinstance(usage,dict) or set(usage)!={'prompt_tokens','completion_tokens','total_tokens'} or
        any(type(v) is not int or v<=0 for v in usage.values()) or
        usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']):raise ValueError('Invalid usage')
    if type(meta['elapsed_ns']) is not int or meta['elapsed_ns']<=0:raise ValueError('Invalid wire latency')
    return meta,message,finish,usage,completion


def probe(client,name,folder):
    request=Client.body(name,True);exchange(client,request,folder)
    _,message,finish,usage,_=receipt(folder,request)
    if finish!='stop' or (message.get('content') or '').strip()!=name or message.get('tool_calls'):raise ValueError('Probe semantic failure')
    return dict(sha256=hashlib.sha256(message['content'].encode()).hexdigest(),usage=usage,finish=finish)


def complete_observations(path,count):
    deadline=time.monotonic()+5
    while True:
        final=observations(path)
        if len(final)==count:return final
        if len(final)>count or time.monotonic()>=deadline:raise ValueError('Missing/extra lifecycle records')
        time.sleep(.005)


def analyze(output,report,cases,native,image):
    if report.get('server_loads')!=1:raise ValueError('Worker was recreated')
    if report['exit_status']!=0 or report['entries']!=schedule(report['seed']):raise ValueError('Incomplete or reordered campaign')
    final=observations(output/'server.stderr.log');identities=set();completions=set();checks=[];code={}
    if len(final)!=170:raise ValueError('Missing/extra lifecycle records')
    for index,entry in enumerate(report['entries']):
        key=entry['kind'],entry['target'];case=cases[key];baseline=native[key];folder=output/f'request-{index:03d}'
        meta,message,finish,usage,completion=receipt(folder,body(case,entry['stream']))
        identity=meta['headers']['x-request-id']
        if identity in identities or completion in completions:raise ValueError('Reused request/completion identity')
        identities.add(identity);completions.add(completion)
        if (finish!='stop' or message.get('tool_calls') or message.get('reasoning_content') or
            not isinstance(message.get('content'),str)):raise ValueError('Incomplete/unexpected HTTP output')
        expected=dict(prompt_tokens=case['prompt_tokens'],completion_tokens=baseline['generated_tokens'],
                      total_tokens=case['prompt_tokens']+baseline['generated_tokens'])
        if usage!=expected or any(type(v) is not int for v in usage.values()):raise ValueError('Native/HTTP usage differs')
        text=message['content'];sha=hashlib.sha256(text.encode()).hexdigest()
        if sha!=baseline['content_sha256']:raise ValueError('Native/HTTP content differs')
        o=final[identity]
        if (o['outcome']!='completed' or not o['response_complete'] or not o['cleanup_complete'] or
            not o['native_called'] or o['native_status'] or o['close_status'] or o['native_reason'] or
            o['native_finish']!=1 or o['input_tokens']!=expected['prompt_tokens'] or
            o['output_tokens']!=expected['completion_tokens']):raise ValueError('Lifecycle/wire mismatch')
        q=quality(entry['kind'],text)
        if entry['kind']=='code':
            if sha not in code:code[sha]=code_check(text,image,output/('code-'+sha))
            q.update(code[sha])
        checks.append(dict(entry,checks=q,content_sha256=sha,elapsed_ms=meta['elapsed_ns']/1e6))
    results=[]
    for k in KINDS:
        for t in TARGETS:
            selected=[c for c in checks if (c['kind'],c['target'])==(k,t)]
            results.append(dict(kind=k,target=t,qualified=all(all(c['checks'].values()) for c in selected),
                checks=selected[0]['checks'],latency_ms={name:summary([c['elapsed_ms'] for c in selected if not c['warmup'] and c['stream']==stream]) for name,stream in [('collected',False),('sse',True)]}))
    for e in report['interruptions']:
        o=final[e['request_id']]
        expected_key=('copy',32768) if e['phase']=='before_output' else ('prose',0)
        if json.loads((output/f"interrupt-{e['run']}-{e['phase']}"/'request.json').read_text())!=body(cases[expected_key],True):raise ValueError('Interruption request changed')
        if o['outcome'] not in ('cancelled','disconnected') or not o['cleanup_complete'] or (e['phase']=='during_output' and not o['native_called']):
            raise ValueError('Injected request did not cancel/retire')
    for name in ('ALPHA','BETA'):
        meta,message,finish,usage,completion=receipt(output/('baseline-'+name),Client.body(name,True))
        if finish!='stop' or (message.get('content') or '').strip()!=name:raise ValueError('Invalid baseline probe')
        signature=dict(sha256=hashlib.sha256(message['content'].encode()).hexdigest(),usage=usage,finish=finish)
        if signature!=report['baselines'][name]:raise ValueError('Baseline receipt changed')
    for recovery in report['recoveries']:
        name='ALPHA' if recovery['phase']=='before_output' else 'BETA'
        if recovery['probe']!=name:raise ValueError('Wrong recovery probe')
        folder=output/f"probe-{recovery['run']}-{recovery['phase']}"
        meta,message,finish,usage,completion=receipt(folder,Client.body(name,True))
        signature=dict(sha256=hashlib.sha256((message.get('content') or '').encode()).hexdigest(),usage=usage,finish=finish)
        if signature!=recovery['signature'] or signature!=report['baselines'][name]:raise ValueError('Recovery receipt changed')
    for folder in [output/('baseline-'+n) for n in ('ALPHA','BETA')]+[output/f"probe-{r['run']}-{r['phase']}" for r in report['recoveries']]:
        meta=json.loads((folder/'metadata.json').read_text());identity=meta['headers']['x-request-id']
        payload=(folder/'response.txt').read_text();completion=response_identity(payload,True)
        if identity in identities or completion in completions:raise ValueError('Reused probe identity')
        identities.add(identity);completions.add(completion);o=final[identity]
        value=json.loads((folder/'request.json').read_text());_,_,finish,usage,_=receipt(folder,value)
        if o['outcome']!='completed' or not o['cleanup_complete'] or not o['response_complete'] or not o['native_called'] or o['native_status'] or o['close_status'] or o['native_reason'] or o['native_finish']!=1 or o['input_tokens']!=usage['prompt_tokens'] or o['output_tokens']!=usage['completion_tokens']:
            raise ValueError('Invalid probe lifecycle')
    expected_interruptions=[(r,p) for r in range(6) for p in ('before_output','during_output')]
    if [(e['run'],e['phase']) for e in report['interruptions']]!=expected_interruptions:raise ValueError('Missing/reordered disruptions')
    if len({e['request_id'] for e in report['interruptions']})!=12 or identities.intersection(e['request_id'] for e in report['interruptions']):raise ValueError('Reused disruption identity')
    m=report['final_metrics'];invariants(m)
    if m['ifn_serving_jobs_retired_total']!=170 or m['ifn_serving_jobs_total{outcome="cancelled"}']!=12:
        raise ValueError('Missing or duplicate native work')
    if [(r['run'],r['phase']) for r in report['recoveries']]!=expected_interruptions:raise ValueError('Missing/reordered recoveries')
    if set(final)!=identities|{e['request_id'] for e in report['interruptions']}:raise ValueError('Unaccounted native work')
    if len(report['checkpoints'])!=6 or not report['samples']:raise ValueError('Missing telemetry')
    for s in report['checkpoints']+report['samples']:
        for k in ('rss_mib','vram_mib','descriptors','threads'):
            if type(s.get(k)) not in (int,float) or not math.isfinite(s[k]) or s[k]<0:raise ValueError('Invalid resource telemetry')
    base=report['checkpoints'][0]
    for s in report['checkpoints']:
        if (s['rss_mib']-base['rss_mib']>256 or device_memory_growth(s,base)>64 or
            s['descriptors']>base['descriptors']+4 or s['threads']>base['threads']):raise ValueError('Steady-state resource growth')
    return dict(native_http_parity=True,transport_and_recovery_passed=True,
                passed_cases=sum(c['qualified'] for c in results),total_cases=12,cases=results)


def interrupt(client,request,output,phase):
    before=client.idle();previous=set(complete_observations(output/'server.stderr.log',int(before['ifn_serving_jobs_retired_total'])))
    connection=client.open(request);response=None
    try:
        client.wait(lambda m:m['ifn_serving_active_jobs']==1)
        if phase=='during_output':
            response=connection.getresponse()
            if response.status!=200:raise ValueError('Injected stream failed to start')
            while True:
                line=response.readline()
                if not line:raise ValueError('Stream ended before interruption')
                if line.startswith(b'data: ') and line[6:].strip()!=b'[DONE]':
                    frame=json.loads(line[6:])
                    if any(c.get('delta',{}).get('content') for c in frame.get('choices',[])):break
        current=client.snapshot()
        if current['ifn_serving_active_jobs']!=1:raise ValueError('Injected request already finished')
        if phase=='before_output' and current['ifn_serving_first_output_seconds_count']!=before['ifn_serving_first_output_seconds_count']:
            raise ValueError('Before-output cancellation was too late')
        reset(connection)
        if response:response.close()
        after=client.idle();invariants(after)
        if after['ifn_serving_jobs_total{outcome="cancelled"}']-before['ifn_serving_jobs_total{outcome="cancelled"}']!=1:
            raise ValueError('Wrong cancellation count')
        final=complete_observations(output/'server.stderr.log',int(after['ifn_serving_jobs_retired_total']));new=set(final)-previous
        if len(new)!=1:raise ValueError('Ambiguous cancellation identity')
        return new.pop()
    finally:
        reset(connection)
        if response:response.close()


def campaign(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
    source=verify(ROOT,a.source_revision,a.source_manifest);epoll_archive(a.keel_archive)
    manifest,cases,native=frozen_inputs(a);identities=artifact_identities(a)
    for name,sha in PINNED.items():
        if identities[str(a.model/name)]!=sha:raise ValueError('Pinned checkpoint required')
    for path in [a.native_capture,a.keel_archive,a.cases/'manifest.json',*[a.cases/c['file'] for c in cases.values()]]:identities[str(path)]=digest(path)
    image=json.loads(subprocess.check_output(['docker','image','inspect',a.code_image],text=True,timeout=30))[0]['Id']
    if not code_check(REFERENCE_CODE,image,a.output/'oracle-positive')['compiled_and_executed']:raise ValueError('Compiler oracle unavailable')
    command,env=server_launch(a,secrets.token_hex(32))
    env.update(INKLEBERRY_TOKENIZER_SHA256=PINNED['tokenizer.json'],INKLEBERRY_WEIGHTS_SHA256=PINNED['model-00001-of-00001.safetensors'],
        INKLEBERRY_SERVE_TOOLS='0',INKLEBERRY_SERVE_PER_PRINCIPAL='2',INKLEBERRY_SERVE_QUEUED='8',
        INKLEBERRY_SERVE_RETAINED='16',INKLEBERRY_SERVE_QUEUE_MS='30000',INKLEBERRY_SERVE_DEADLINE_MS='120000',INKLEBERRY_SERVE_STALL_MS='5000')
    for p in [Path(command[0]),a.output/'bundle/lib/libinkleberry_backend.so.1']:identities[str(p)]=digest(p)
    (a.output/'manifest.json').write_text(json.dumps(dict(source=source,artifacts=identities,workload=manifest,
        compiler_image_id=image,command=command,gpu_uuid=a.gpu,backend='epoll',profile='nvfp4-ar',
        cache_reuse='disabled by HTTP policy',sampling_period_seconds=.5),indent=2)+'\n')
    report=dict(completed=False,server_loads=1,seed=a.seed,entries=[],interruptions=[],recoveries=[],baselines={},samples=[],checkpoints=[])
    process=None;drain=None;sampler=None;stop=threading.Event();errors=[];started=time.monotonic()
    try:
        with (a.output/'server.stderr.log').open('x') as stderr, (a.output/'history.jsonl').open('x') as history:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,env=env)
            report['server_pid']=process.pid
            if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No native listen event')
            client=Client(listening_port(process.stdout.readline()),Path(env['INKLEBERRY_API_KEY_FILE']).read_text().strip(),history)
            def discard():
                for _ in process.stdout:pass
            drain=threading.Thread(target=discard);drain.start()
            def sample():
                while not stop.is_set():
                    try:
                        report['samples'].append(resource_sample(process.pid,a.gpu))
                        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
                        if any(line.split(',')[0].strip()==a.gpu and line.split(',')[1].strip()!=str(process.pid) for line in apps.splitlines()):raise ValueError('Foreign GPU process appeared')
                    except Exception as e:errors.append(str(e));return
                    stop.wait(.5)
            sampler=threading.Thread(target=sample);sampler.start();client.idle()
            for name in ('ALPHA','BETA'):report['baselines'][name]=probe(client,name,a.output/('baseline-'+name))
            for index,entry in enumerate(schedule(a.seed)):
                if errors or process.poll() is not None:raise ValueError('Worker/telemetry failure: '+str(errors))
                case=cases[entry['kind'],entry['target']]
                exchange(client,body(case,entry['stream']),a.output/f'request-{index:03d}')
                report['entries'].append(entry);client.idle()
                if (index+1)%24==0:
                    r=entry['run']
                    for phase,key in [('before_output',('copy',32768)),('during_output',('prose',0))]:
                        folder=a.output/f'interrupt-{r}-{phase}';folder.mkdir()
                        (folder/'request.json').write_text(json.dumps(body(cases[key],True))+'\n')
                        identity=interrupt(client,body(cases[key],True),a.output,phase)
                        report['interruptions'].append(dict(run=r,phase=phase,request_id=identity))
                        name='ALPHA' if phase=='before_output' else 'BETA';begin=time.monotonic()
                        signature=probe(client,name,a.output/f'probe-{r}-{phase}');elapsed=time.monotonic()-begin
                        if signature!=report['baselines'][name]:raise ValueError('Post-cancel probe drift')
                        report['recoveries'].append(dict(run=r,phase=phase,probe=name,signature=signature,seconds=elapsed))
                    report['checkpoints'].append(resource_sample(process.pid,a.gpu))
                    (a.output/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
                    print(json.dumps(dict(completed=len(report['entries']),run=r)),flush=True)
            report['final_metrics']=client.idle();stop.set();sampler.join(timeout=20)
            if sampler.is_alive() or errors:raise ValueError('Incomplete telemetry')
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=45):raise ValueError('Unclean server shutdown')
        report['exit_status']=process.returncode
        for path,sha in identities.items():
            if digest(Path(path))!=sha:raise ValueError('Artifact changed')
        if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
        report['analysis']=analyze(a.output,report,cases,native,image);report['completed']=True
    except BaseException as e:report['failure']=str(e);raise
    finally:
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
    for name in ('server','provider','counter','model','output','cases','native-capture','keel-archive'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path)
    p.add_argument('--code-image',required=True);p.add_argument('--seed',type=int,default=5090);p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();a.profile='ar'
    if sys.platform!='linux' or not a.gpu.startswith('GPU-') or not 0<=a.seed<=0xffffffff:p.error('Linux, explicit GPU UUID and uint32 seed required')
    for name in ('server','provider','counter','model','cases','native_capture','keel_archive'):setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    (a.output/'command.json').write_text(json.dumps(command)+'\n')
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='2400',INKLEBERRY_TEST_LONG_RUN='1'),timeout=2430)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
