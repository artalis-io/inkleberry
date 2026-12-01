#!/usr/bin/env python3
"""Opt-in HTTP prefix reuse: real cold/warm work, cancellation, unchanged answers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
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
from qualify_context import listening_port
from qualify_http import Client, resource_sample, device_memory_growth, summary
from qualify_long_tools import artifact_identities, server_launch
from qualify_mixed_http import invariants
from qualify_heldout_http import frozen_inputs, epoll_archive, body, exchange, receipt, interrupt, complete_observations
from precision_tradeoff import KINDS, TARGETS, PINNED, quality, code_check, REFERENCE_CODE

ROOT=Path(__file__).resolve().parents[1]
TOKENS='ifn_serving_prefix_reused_tokens_total'
HITS='ifn_serving_prefix_reuse_requests_total'


def grade(output,report,cases,native,image):
    expected=[(k,t,r) for k in KINDS for t in TARGETS for r in range(6)]
    if report.get('server_loads')!=1:raise ValueError('Worker was recreated')
    if report['exit_status'] or [(e['kind'],e['target'],e['run']) for e in report['entries']]!=expected:
        raise ValueError('Failed/incomplete prefix campaign')
    m=report['final_metrics'];invariants(m)
    count=len(KINDS)*len(TARGETS)
    if m['ifn_serving_jobs_retired_total']!=count*7 or m['ifn_serving_jobs_total{outcome="cancelled"}']!=count:
        raise ValueError('Work accounting differs')
    final=complete_observations(output/'server.stderr.log',count*7);ids=set();completions=set();checks=[];code={}
    for i,e in enumerate(report['entries']):
        key=e['kind'],e['target'];folder=output/f'request-{i:03d}';request=body(cases[key],bool(e['run']%2))
        meta,message,finish,usage,completion=receipt(folder,request);identity=meta['headers']['x-request-id']
        if identity in ids or completion in completions:raise ValueError('Reused HTTP/completion identity')
        completions.add(completion)
        ids.add(identity);o=final[identity];base=native[key];text=message.get('content')
        if (finish!='stop' or not isinstance(text,str) or hashlib.sha256(text.encode()).hexdigest()!=base['content_sha256'] or
            usage['prompt_tokens']!=cases[key]['prompt_tokens'] or usage['completion_tokens']!=base['generated_tokens']):
            raise ValueError('Cached response differs from native uncached baseline')
        if o['outcome']!='completed' or not o['response_complete'] or not o['cleanup_complete'] or not o['native_called'] or o['native_reason'] or o['native_finish']!=1 or o['native_status'] or o['close_status'] or o['input_tokens']!=usage['prompt_tokens'] or o['output_tokens']!=usage['completion_tokens']:
            raise ValueError('Cached request lifecycle failed')
        invariants(e['before']);invariants(e['after'])
        delta=e['after'][TOKENS]-e['before'][TOKENS];hits=e['after'][HITS]-e['before'][HITS]
        if e['after']['ifn_serving_prefix_cache_enabled']!=1 or not 0<=delta<=usage['prompt_tokens'] or hits!=int(delta>0):
            raise ValueError('Invalid prefix accounting')
        if (e['run']==0 and delta) or (e['run'] and e['target'] and not delta):raise ValueError('Cold miss/warm hit contract failed')
        if e['after']['ifn_serving_jobs_retired_total']-e['before']['ifn_serving_jobs_retired_total']!=1:
            raise ValueError('Unexpected extra request')
        q=quality(e['kind'],text);sha=base['content_sha256']
        if e['kind']=='code':
            if sha not in code:code[sha]=code_check(text,image,output/('code-'+sha))
            q.update(code[sha])
        checks.append(dict(e,checks=q,reused_tokens=delta,first_output_ms=o['first_output_ns']/1e6,latency_ms=meta['elapsed_ns']/1e6))
    if [(e['kind'],e['target']) for e in report['cancellations']]!=[(k,t) for k in KINDS for t in TARGETS]:
        raise ValueError('Missing cancellations')
    for c in report['cancellations']:
        o=final[c['request_id']]
        if c['request_id'] in ids or o['outcome'] not in ('cancelled','disconnected') or not o['native_called'] or not o['cleanup_complete']:
            raise ValueError('Cancellation did not retire')
        ids.add(c['request_id'])
    if ids!=set(final):raise ValueError('Unaccounted jobs')
    if len(report['checkpoints'])!=count or not report['samples']:raise ValueError('Missing resource telemetry')
    for s in report['checkpoints']+report['samples']:
        for k in ('rss_mib','vram_mib','threads','descriptors'):
            if type(s.get(k)) not in (int,float) or not math.isfinite(s[k]) or s[k]<0:raise ValueError('Invalid resource sample')
    first=report['checkpoints'][0]
    for s in report['checkpoints']:
        if s['rss_mib']-first['rss_mib']>256 or device_memory_growth(s,first)>64 or s['descriptors']>first['descriptors']+4 or s['threads']>first['threads']:
            raise ValueError('Steady-state resource growth')
    result=[]
    for k in KINDS:
        for t in TARGETS:
            chosen=[c for c in checks if (c['kind'],c['target'])==(k,t)]
            result.append(dict(kind=k,target=t,quality_passed=all(all(c['checks'].values()) for c in chosen),
                checks=chosen[0]['checks'],cold_first_output_ms=chosen[0]['first_output_ms'],
                warm_first_output_ms=summary([c['first_output_ms'] for c in chosen[1:]]),
                warm_latency_ms=summary([c['latency_ms'] for c in chosen[1:]]),reused_tokens=[c['reused_tokens'] for c in chosen]))
    return dict(passed=True,quality_cases_passed=sum(c['quality_passed'] for c in result),cases=result)


def campaign(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
    source=verify(ROOT,a.source_revision,a.source_manifest);epoll_archive(a.keel_archive)
    manifest,cases,native=frozen_inputs(a);identities=artifact_identities(a)
    for name,sha in PINNED.items():
        if identities[str(a.model/name)]!=sha:raise ValueError('Pinned model required')
    for p in [a.native_capture,a.keel_archive,a.cases/'manifest.json',*[a.cases/c['file'] for c in cases.values()]]:identities[str(p)]=digest(p)
    image=json.loads(subprocess.check_output(['docker','image','inspect',a.code_image],text=True,timeout=30))[0]['Id']
    if not code_check(REFERENCE_CODE,image,a.output/'oracle-positive')['compiled_and_executed']:raise ValueError('Compiler oracle failed')
    command,env=server_launch(a,secrets.token_hex(32))
    env.update(INKLEBERRY_TOKENIZER_SHA256=PINNED['tokenizer.json'],INKLEBERRY_WEIGHTS_SHA256=PINNED['model-00001-of-00001.safetensors'],
        INKLEBERRY_SERVE_TOOLS='0',INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB=str(a.host_budget_mib),
        INKLEBERRY_SERVE_DEADLINE_MS='120000',INKLEBERRY_SERVE_STALL_MS='5000')
    for p in [Path(command[0]),a.output/'bundle/lib/libinkleberry_backend.so.1']:identities[str(p)]=digest(p)
    (a.output/'manifest.json').write_text(json.dumps(dict(source=source,artifacts=identities,workload=manifest,
        command=command,gpu_uuid=a.gpu,backend='epoll',profile='nvfp4-ar',host_budget_mib=a.host_budget_mib,compiler_image_id=image),indent=2)+'\n')
    report=dict(completed=False,server_loads=1,entries=[],cancellations=[],samples=[],checkpoints=[]);stop=threading.Event();errors=[]
    process=None;drain=None;sampler=None;started=time.monotonic()
    try:
        with (a.output/'server.stderr.log').open('x') as stderr:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,env=env);report['server_pid']=process.pid
            if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No ready/listen event')
            client=Client(listening_port(process.stdout.readline()),Path(env['INKLEBERRY_API_KEY_FILE']).read_text().strip())
            def discard():
                for _ in process.stdout:pass
            drain=threading.Thread(target=discard);drain.start()
            def sample():
                while not stop.is_set():
                    try:
                        report['samples'].append(resource_sample(process.pid,a.gpu))
                        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
                        if any(line.split(',')[0].strip()==a.gpu and line.split(',')[1].strip()!=str(process.pid) for line in apps.splitlines()):raise ValueError('Foreign GPU process')
                    except Exception as e:errors.append(str(e));return
                    stop.wait(.5)
            sampler=threading.Thread(target=sample);sampler.start()
            for k in KINDS:
                for t in TARGETS:
                    if process.poll() is not None or errors:raise ValueError('Worker/telemetry failure: '+str(errors))
                    identity=interrupt(client,body(cases['prose',0],True),a.output,'during_output')
                    report['cancellations'].append(dict(kind=k,target=t,request_id=identity))
                    for r in range(6):
                        before=client.idle();index=len(report['entries'])
                        exchange(client,body(cases[k,t],bool(r%2)),a.output/f'request-{index:03d}')
                        after=client.idle();report['entries'].append(dict(kind=k,target=t,run=r,before=before,after=after))
                    report['checkpoints'].append(resource_sample(process.pid,a.gpu))
                    (a.output/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
                    print(json.dumps(dict(completed=len(report['entries']),kind=k,target=t)),flush=True)
            report['final_metrics']=client.idle();stop.set();sampler.join(timeout=20)
            if errors or sampler.is_alive():raise ValueError('Incomplete telemetry')
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=45):raise ValueError('Unclean shutdown')
        report['exit_status']=process.returncode
        for p,sha in identities.items():
            if digest(Path(p))!=sha:raise ValueError('Artifact changed')
        if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
        report['analysis']=grade(a.output,report,cases,native,image);report['completed']=True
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
    p.add_argument('--code-image',required=True);p.add_argument('--host-budget-mib',type=int,default=2048)
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args();a.profile='ar'
    if sys.platform!='linux' or not a.gpu.startswith('GPU-') or not 1<=a.host_budget_mib<=1048576:p.error('Linux, GPU UUID and bounded host budget required')
    for name in ('server','provider','counter','model','cases','native_capture','keel_archive'):setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    (a.output/'command.json').write_text(json.dumps(command)+'\n')
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='2400',INKLEBERRY_TEST_LONG_RUN='1'),timeout=2430)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
