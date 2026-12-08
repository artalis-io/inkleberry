#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Persistent opt-in B2 HTTP qualification. No kernel changes or native throughput claims."""
import argparse
import concurrent.futures
import hashlib
import json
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
from qualify_http import Client, reset, resource_sample, summary
from qualify_long_tools import server_launch, artifact_identities, decode_response, SPEC, validate_turn
from run_mma_long import CASES as LONG_CASES, score as score_long
from qualify_mixed_http import response_identity
from qualify_mixed_http import count_request, observations, check_resources

ROOT=Path(__file__).resolve().parents[1]
PROFILE='grouped-mma-v1'

def check_idle(m):
    for key in ('ifn_serving_active_jobs','ifn_serving_queued_jobs','ifn_serving_retained_jobs','ifn_http_retained_responses'):
        if m[key]!=0:raise ValueError('Unretired cohort: '+key)
    if m['ifn_serving_ready']!=1 or m['ifn_serving_throughput_enabled']!=1:
        raise ValueError('Wrong policy/readiness')
    if m['ifn_serving_jobs_admitted_total']!=m['ifn_serving_jobs_retired_total']:
        raise ValueError('Accounting mismatch')
    for reason in ('provider','notification','rejected'):
        if m[f'ifn_serving_jobs_total{{outcome="{reason}"}}']:
            raise ValueError('Unexpected worker failure: '+reason)

def long_exchange(client, name, prompt, output, started=None):
    body=dict(model='inkling-mini',messages=[dict(role='user',content=prompt)],max_tokens=8192,
              temperature=0,stream=True,stream_options=dict(include_usage=True))
    start=time.monotonic();connection=client.open(body)
    try:
        response=connection.getresponse();headers={k.lower():v for k,v in response.getheaders()}
        if headers.get('x-inkleberry-execution-profile')!=client.execution_profile:raise ValueError('Long profile changed')
        first=response.readline().decode() if started is not None else ''
        if started is not None:started.set()
        wire=first+response.read().decode();output.write_text(wire)
        response_identity(wire,True)
        message,finish,usage=decode_response(response.status,headers,wire,True)
        if finish!='stop' or usage['completion_tokens']<1024:raise ValueError('Incomplete/short long output')
        text=message.get('content') or ''
        score_long(name,text.strip(),None)
        return dict(signature=dict(sha256=hashlib.sha256(text.encode()).hexdigest(),usage=usage,finish=finish),
                    seconds=time.monotonic()-start,wire_sha256=digest(output))
    finally:connection.close()

def tool_exchange(client, request, output):
    start=time.monotonic();connection=client.open(request)
    try:
        response=connection.getresponse();headers={k.lower():v for k,v in response.getheaders()}
        if headers.get('x-inkleberry-execution-profile')!=client.execution_profile:raise ValueError('Tool profile changed')
        wire=response.read().decode();output.write_text(wire);response_identity(wire,True)
        message,finish,usage=decode_response(response.status,headers,wire,True)
        return message,finish,usage,time.monotonic()-start
    finally:connection.close()

def campaign(a):
    execution_profile='grouped-mma-mtp1-v1' if a.profile=='mtp1' else PROFILE
    source=verify(ROOT,a.source_revision,a.source_manifest)
    identities=artifact_identities(a)
    report_long=[]
    key=secrets.token_hex(32)
    command,env=server_launch(a,key)
    env.update(INKLEBERRY_SERVE_PREFILL_SLICES='1' if a.prefill_slices else '0',INKLEBERRY_SERVE_REFILL='1' if a.refill else '0',INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_COHORT_WAIT_MS='10',
               INKLEBERRY_SERVE_CONTEXT_TOKENS='32768',INKLEBERRY_SERVE_TOOLS='1' if a.tools else '0',
               INKLEBERRY_SERVE_PREFIX_CACHE='0',INKLEBERRY_SERVE_PER_PRINCIPAL='4',
               INKLEBERRY_SERVE_RETAINED='16',INKLEBERRY_SERVE_QUEUED='8',
               INKLEBERRY_SERVE_QUEUE_MS='30000',INKLEBERRY_SERVE_DEADLINE_MS='120000',
               INKLEBERRY_SERVE_STALL_MS='1000')
    if a.soak:
        if a.profile=='ar':env.pop('INKLEBERRY_SERVE_PREFILL_SLICES',None)  # exercise production default
        else:env.update(INKLEBERRY_SERVE_TOOLS='1',INKLEBERRY_SERVE_COHORT_WAIT_MS='100',INKLEBERRY_SERVE_STALL_MS='5000')
        env['INKLEBERRY_SERVE_DEADLINE_MS']='20000'
        env['INKLEBERRY_SERVE_QUEUE_MS']='5000'
    process=None;drain=None;report=dict(passed=False,server_loads=1,pairs=[],cancellations=[],samples=[],early_completions=[])
    for path in (Path(command[0]),a.output/'bundle/lib/libinkleberry_backend.so.1'):
        identities[str(path)]=digest(path)
    manifest=dict(source=source,artifacts=identities,gpu=a.gpu,policy='throughput',profile=execution_profile,
                  refill=a.refill,prefill_slices=a.prefill_slices,soak=a.soak,seconds=a.seconds,seed=a.seed,deadline_ms=20000 if a.soak else 120000,stall_ms=5000 if a.soak and a.profile=='mtp1' else 1000,soak_mode='fixed' if a.soak and a.profile=='mtp1' else 'sliced' if a.soak else None,cohort_wait_ms=100 if a.soak and a.profile=='mtp1' else 10,context_tokens=32768,repetitions=a.repetitions,warmup_repetitions=1,long_output=a.long_output,long_cases=a.long_cases,tools=a.tools)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        with (a.output/'server.stderr.log').open('x') as log, (a.output/'history.jsonl').open('x') as history:
            process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=log,text=True)
            if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No ready/listen event')
            ready=process.stdout.readline()
            if not ready.strip():raise ValueError('Server exited before listen; inspect server.stderr.log')
            port=listening_port(ready)
            def discard():
                for _ in process.stdout:pass
            drain=threading.Thread(target=discard);drain.start()
            client=Client(port,key,history,execution_profile=execution_profile)
            if client.snapshot()['ifn_serving_prefill_slices_enabled'] != int(a.prefill_slices):
                raise ValueError('Requested prefill mode not active')
            if a.tokenizer:
                subprocess.run([sys.executable,str(ROOT/'tools/qualify_tokenizer.py'),
                    '--base-url',f'http://127.0.0.1:{port}',
                    '--key-file',str(a.output/'api-key'),'--output',str(a.output/'tokenizer.json'),
                    '--source-revision',a.source_revision],check=True,timeout=240)
                report['tokenizer']=json.loads((a.output/'tokenizer.json').read_text())
                check_idle(client.idle())
            baseline={name:client.probe(name)[0] for name in ('ALPHA','BETA')}
            for name in baseline:
                expected=count_request(a.counter,a.model,Client.body(name),a.output/(name+'.json'))
                if baseline[name]['usage']['prompt_tokens']!=expected:raise ValueError('Input usage mismatch')
            if a.soak:
                if a.profile=='mtp1':
                    from fixed_cohort_soak import run as soak_run
                else:
                    from cohort_soak import run as soak_run
                report['soak']=soak_run(client,a,process.pid)
                report['metrics']=client.idle();check_idle(report['metrics'])
            else:
                long_cases=[case for name in a.long_cases for case in LONG_CASES if case[0]==name] if a.long_output else []
                long_baselines={name:long_exchange(client,name,prompt,a.output/(name+'-solo.sse')) for name,prompt in long_cases}
                for name,prompt in long_cases:
                    value=dict(model='inkling-mini',messages=[dict(role='user',content=prompt)])
                    expected=count_request(a.counter,a.model,value,a.output/(name+'-input.json'))
                    if long_baselines[name]['signature']['usage']['prompt_tokens']!=expected:
                        raise ValueError('Long input usage mismatch')
                if a.refill and a.long_output:
                    # Solo long request owns physical slot 0; probes must refill 1.
                    name,prompt=next(c for c in long_cases if c[0]=='copy')
                    started=threading.Event()
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        peer=pool.submit(long_exchange,client,name,prompt,a.output/'refill-slot1.sse',started)
                        if not started.wait(timeout=60):raise ValueError('Long solo produced no output')
                        for _ in range(3):
                            if client.probe('ALPHA',True)[0]!=baseline['ALPHA']:raise ValueError('Slot1 probe diverged')
                            if peer.done():raise ValueError('Slot1 probe waited for peer completion')
                        if peer.result(timeout=120)['signature']!=long_baselines[name]['signature']:
                            raise ValueError('Slot1 peer diverged')
                    check_idle(client.idle())
                if a.prefill_slices:
                    from prefill_fairness import cancel_pending
                    report['pending_cancellations']=cancel_pending(client,a.counter,a.model,
                        a.output/'pending-cancel',a.repetitions)
                if a.prefill_fairness:
                    from prefill_fairness import run as fairness
                    report['before_fairness_warmup']=resource_sample(process.pid,a.gpu)
                    report['prefill_fairness']=fairness(client,a.counter,a.model,a.output/'prefill-fairness',a.repetitions,client.snapshot,
                                                       lambda:resource_sample(process.pid,a.gpu))
                client.idle();base=resource_sample(process.pid,a.gpu);report['samples'].append(base)
                for repetition in range(a.repetitions+1):
                    barrier=threading.Barrier(3)
                    def request(name):
                        barrier.wait(timeout=10)
                        return client.probe(name,True)
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        futures=[pool.submit(request,n) for n in ('ALPHA','BETA')]
                        barrier.wait(timeout=10)
                        active=client.wait(lambda m:m['ifn_serving_active_jobs']==2)
                        replies=[f.result(timeout=30) for f in futures]
                    for name,(signature,elapsed,first) in zip(('ALPHA','BETA'),replies):
                        if signature!=baseline[name]:raise ValueError('Solo/cohort output or usage divergence')
                        report['pairs'].append(dict(repetition=repetition,warmup=repetition==0,
                            name=name,signature=signature,seconds=elapsed,first_output_seconds=first))
                    idle=client.idle();check_idle(idle)
                    sample=resource_sample(process.pid,a.gpu);report['samples'].append(sample);check_resources(sample,base)
                for repetition in range(a.repetitions+1 if a.long_output else 0):
                    barrier=threading.Barrier(3)
                    def request_long(case, started=None):
                        name,prompt=case
                        if not a.refill:barrier.wait(timeout=10)
                        return name,long_exchange(client,name,prompt,a.output/(name+'-pair-'+str(repetition)+'.sse'),started)
                    before=client.snapshot()['ifn_serving_jobs_retired_total']
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        if a.refill:
                            # Shorter extraction starts alone in slot0; copy refills slot1.
                            ordered=sorted(long_cases,key=lambda c:c[0]!='extraction')
                            started=threading.Event()
                            futures=[pool.submit(request_long,ordered[0],started)]
                            if not started.wait(timeout=60):raise ValueError('Staggered request produced no output')
                            futures.append(pool.submit(request_long,ordered[1]))
                        else:
                            futures=[pool.submit(request_long,case) for case in long_cases]
                            barrier.wait(timeout=10)
                        client.wait(lambda m:m['ifn_serving_active_jobs']==2)
                        first=next(concurrent.futures.as_completed(futures,timeout=120))
                        name,early=first.result()
                        peer=next(f for f in futures if f is not first)
                        if peer.done():raise ValueError('Long pair did not demonstrate independent completion')
                        observed=client.wait(lambda m:m['ifn_serving_active_jobs']==1 and
                                            m['ifn_serving_jobs_retired_total']>=before+1)
                        # Admit a fresh request while the original peer still runs.
                        # It can reuse the retired job slot, but not the GPU lane.
                        queued=pool.submit(client.probe,'ALPHA',True)
                        if a.refill:
                            if queued.result(timeout=30)[0]!=baseline['ALPHA']:raise ValueError('Refill probe diverged')
                            if peer.done():raise ValueError('Refill waited for original peer')
                            waiting=client.snapshot()
                        else:
                            waiting=client.wait(lambda m:m['ifn_serving_active_jobs']==1 and m['ifn_serving_queued_jobs']==1)
                            if queued.done():raise ValueError('New request bypassed the fixed-cohort owner lease')
                        replies=[f.result(timeout=120) for f in futures]
                        if queued.result(timeout=30)[0]!=baseline['ALPHA']:
                            raise ValueError('Reused HTTP job slot changed the queued probe')
                        report['early_completions'].append(dict(repetition=repetition,warmup=repetition==0,
                            first=name,seconds=early['seconds'],observed=observed,queued=waiting))
                    for name,result in replies:
                        if result['signature']!=long_baselines[name]['signature']:raise ValueError('Long solo/cohort divergence')
                        report_long.append(dict(name=name,repetition=repetition,warmup=repetition==0,**result))
                    check_idle(client.idle())
                    sample=resource_sample(process.pid,a.gpu);report['samples'].append(sample);check_resources(sample,base)
                if a.refill and a.long_output:
                    metrics=client.snapshot()
                    for slot in (0,1):
                        if metrics[f'ifn_serving_refill_admissions_total{{slot="{slot}"}}']<a.repetitions:
                            raise ValueError('Both physical slots were not refilled repeatedly')
                report['long_pairs']=report_long
                report['tool_roundtrips']=[]
                if a.tools:
                    for repetition in range(a.repetitions+1):
                        record='ORDER-A-935';value='cobalt-river-4371'
                        messages=[dict(role='user',content='Call lookup_record with id '+record+'.')]
                        turns=[]
                        for turn in range(2):
                            request=dict(model='inkling-mini',messages=messages,tools=[SPEC],max_tokens=1024,
                                         temperature=0,stream=True,stream_options=dict(include_usage=True))
                            expected=count_request(a.counter,a.model,request,a.output/f'tool-{repetition}-{turn}-input.json')
                            barrier=threading.Barrier(3)
                            def raw():
                                barrier.wait(timeout=10)
                                return tool_exchange(client,request,a.output/f'tool-{repetition}-{turn}.sse')
                            def peer():
                                barrier.wait(timeout=10);return client.probe('BETA',True)
                            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                                first=pool.submit(raw);second=pool.submit(peer);barrier.wait(timeout=10)
                                client.wait(lambda m:m['ifn_serving_active_jobs']==2)
                                message,finish,usage,elapsed=first.result(timeout=60)
                                if second.result(timeout=30)[0]!=baseline['BETA']:raise ValueError('Raw-token tool stream changed text peer')
                            if turn==0:
                                call=validate_turn(message,finish,usage,expected,record_id=record)
                                messages=messages+[message,dict(role='tool',tool_call_id=call['id'],content=json.dumps(dict(value=value))),
                                                   dict(role='user',content='Return only the value just returned by the tool.')]
                            else:validate_turn(message,finish,usage,expected,answer=value)
                            turns.append(dict(finish=finish,usage=usage,seconds=elapsed))
                            check_idle(client.idle())
                        report['tool_roundtrips'].append(dict(repetition=repetition,warmup=repetition==0,turns=turns))
                # Accepted active disconnect. Exact native phase is not inferred from HTTP.
                long_body=dict(model='inkling-mini',messages=[dict(role='user',content='Count from 1 to 10000, one number per line. Continue counting.')],
                               max_tokens=8192,temperature=0,stream=True)
                for repetition in range(a.repetitions):
                    before=client.idle()
                    connection=client.open(long_body)
                    with concurrent.futures.ThreadPoolExecutor(1) as pool:
                        peer=pool.submit(client.probe,'BETA',True)
                        response=connection.getresponse()
                        if response.status!=200 or response.getheader('X-Inkleberry-Execution-Profile')!=execution_profile:
                            raise ValueError('Cancellation request was not activated')
                        while True:
                            line=response.readline()
                            if not line:raise ValueError('Cancellation request finished before injection')
                            if line.startswith(b'data: ') and b'"content"' in line:break
                        reset(connection)
                        signature,_,_=peer.result(timeout=30)
                        if signature!=baseline['BETA']:raise ValueError('Disconnect changed peer output')
                    after=client.idle();check_idle(after)
                    delta=after['ifn_serving_jobs_total{outcome="cancelled"}']-before['ifn_serving_jobs_total{outcome="cancelled"}']
                    if delta!=1:raise ValueError('Expected exactly one accepted disconnect cancellation')
                    report['cancellations'].append(dict(repetition=repetition,before=before,after=after))
                    if client.probe('ALPHA',True)[0]!=baseline['ALPHA']:raise ValueError('Recovery probe diverged')
                # Explicitly invalid sampling must be rejected before native execution.
                bad=Client.body('ALPHA');bad['temperature']=.5
                if client.read(bad)[0]!=400:raise ValueError('Unsupported sampling accepted')
                report['metrics']=client.idle();check_idle(report['metrics'])
                last=resource_sample(process.pid,a.gpu);report['samples'].append(last);check_resources(last,base)
                if client.probe('ALPHA')[0]!=baseline['ALPHA']:raise ValueError('Final probe diverged')
                report['metrics']=client.idle();check_idle(report['metrics'])
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=45):raise ValueError('Unclean shutdown')
            drain.join(timeout=5)
        terminals=observations(a.output/'server.stderr.log')
        completed=[v for v in terminals.values() if v['event']=='finished']
        if len(completed)!=report['metrics']['ifn_serving_jobs_retired_total']:
            raise ValueError('Missing terminal observation/accounting')
        if a.prefill_slices and not a.soak:
            pending=[v for v in completed if v.get('outcome')=='cancelled' and
                     v.get('input_tokens')==report['pending_cancellations'][0]['prompt_tokens']]
            if len(pending)!=a.repetitions or any(v.get('output_tokens')!=0 for v in pending):
                raise ValueError('Pending cancellation published generation or lost terminal accounting')
        if a.soak:
            if a.profile=='mtp1':
                from fixed_cohort_soak import grade as soak_grade
            else:
                from cohort_soak import grade as soak_grade
            report['soak']['grade']=soak_grade(a.output/'soak',a.counter,a.model,report['soak'],terminals)
        report['terminal_observations']=len(terminals)
        report['exit_status']=process.returncode
        report['latency_seconds']=summary([v['seconds'] for v in report['pairs'] if not v['warmup']])
        report['first_output_seconds']=summary([v['first_output_seconds'] for v in report['pairs'] if not v['warmup']])
        if source['source_files']!=verify(ROOT,a.source_revision,a.source_manifest)['source_files']:
            raise ValueError('Source changed during qualification')
        if any(digest(Path(path))!=value for path,value in identities.items()):
            raise ValueError('Artifact changed during qualification')
        report['passed']=True
    except BaseException as error:
        report['failure']=str(error)
        raise
    finally:
        if process and process.poll() is None:
            process.send_signal(signal.SIGTERM);process.wait(timeout=45)
        if drain:drain.join(timeout=5)
        (a.output/'api-key').unlink(missing_ok=True)
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('pairs','cancellations','samples','soak')}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('server','provider','counter','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path);p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--soak',action='store_true',help='Seeded persistent AR sliced-prefill or MTP1 fixed-cohort episodes')
    p.add_argument('--seconds',type=int,default=0,help='Measured soak duration after warmup, <=20h')
    p.add_argument('--seed',type=int,default=5090)
    p.add_argument('--prefill-slices',action='store_true',help='Use bounded provider ID7 admission')
    p.add_argument('--prefill-fairness',action='store_true',help='Measure long-prompt admission stalls against solo controls')
    p.add_argument('--refill',action='store_true',help='Qualify opt-in HTTP lane refill')
    p.add_argument('--tools',action='store_true')
    p.add_argument('--tokenizer',action='store_true',help='Count parity and scratch isolation during SSE; requires tools')
    p.add_argument('--long-output',action='store_true')
    p.add_argument('--long-cases',nargs=2,choices=['json','copy','extraction'],default=['json','copy'])
    p.add_argument('--profile',choices=['ar','mtp1'],default='ar')
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if a.tokenizer and not a.tools:p.error('Tokenizer parity requires --tools')
    if a.profile=='mtp1' and (a.refill or a.prefill_slices or a.prefill_fairness):
        p.error('MTP1 qualification requires fixed cohorts without refill/sliced prefill')
    if not 0<=a.seconds<=72000 or not 0<=a.seed<=0xffffffff:p.error('Invalid duration/seed')
    if a.seconds and not a.soak:p.error('Duration requires --soak')
    if a.soak:
        if a.tools or a.long_output or a.prefill_fairness:p.error('Soak owns its workload matrix')
        a.refill=a.prefill_slices=a.profile=='ar'
        if a.profile=='mtp1':a.tools=True
    if a.prefill_slices and not a.refill:p.error('Prefill slices require --refill')
    if a.prefill_fairness and not a.refill:p.error('Fairness qualification requires --refill')
    if not 1<=a.repetitions<=100:p.error('Repetitions must be 1..100')
    if a.refill and a.long_output and set(a.long_cases)!={'copy','extraction'}:p.error('Refill long cases must be copy/extraction')
    if len(set(a.long_cases))!=2:p.error('Long cases must be distinct')
    for name in ('server','provider','counter','model'):setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    if sys.platform!='linux':p.error('Native qualification requires Linux')
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),
             sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,
        INKLEBERRY_TEST_TIMEOUT_SECONDS=str(a.seconds+1800),INKLEBERRY_TEST_LONG_RUN='1'),timeout=a.seconds+1830)
    if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':main()
