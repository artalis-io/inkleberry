#!/usr/bin/env python3
"""Matched profile measurements on an owned HTTP server; never an existing endpoint."""
import argparse
import ast
import statistics
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_context import listening_port
from qualify_http import Client, resource_sample, summary
from qualify_long_tools import (artifact_identities, server_launch, decode_response, SPEC,
                               tool_count, validate_turn)
ROOT=Path(__file__).resolve().parents[1]
NAMES=('arithmetic','explanation','prose','code','code-edit','extraction','retrieval')


def measure(client,body):
    start=time.monotonic_ns();connection=client.open(body);first=None;frames=[]
    try:
        response=connection.getresponse();headers={k.lower():v for k,v in response.getheaders()}
        if response.status!=200:raise ValueError('Ordinary HTTP request failed: '+str(response.status))
        while True:
            line=response.readline()
            if not line:break
            text=line.decode()
            frames.append(text)
            if text.startswith('data: ') and text[6:].strip()!='[DONE]':
                chunk=json.loads(text[6:])
                if any(c.get('delta',{}).get(k) for c in chunk.get('choices',[]) for k in ['content','reasoning_content','tool_calls']):
                    if first is None:first=time.monotonic_ns()
        end=time.monotonic_ns()
        message,finish,usage=decode_response(response.status,headers,''.join(frames),True)
        if first is None:raise ValueError('No visible output')
        return dict(request_id=headers['x-request-id'],message=message,finish=finish,usage=usage,
                    ttft_seconds=(first-start)/1e9,elapsed_seconds=(end-start)/1e9)
    finally:connection.close()


def quality(name,message,finish):
    text=(message.get('content') or '').strip();checks=dict(complete=finish=='stop',nonempty=bool(text))
    if name=='arithmetic':checks['answer']=text=='17'
    elif name=='retrieval':checks['answer']=text=='COBALT-7319'
    elif name=='extraction':
        try:checks['answer']=json.loads(text)==dict(name='Acme',quantity=17)
        except ValueError:checks['answer']=False
    elif name=='code-edit':
        try:
            code=text.split('```')[1].removeprefix('python').strip() if '```' in text else text
            tree=ast.parse(code);functions=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)]
            checks['syntax']=bool(functions)
            checks['mutable_default_removed']=all(not isinstance(d,(ast.List,ast.Dict,ast.Set)) for f in functions for d in f.args.defaults)
        except (SyntaxError,IndexError):checks['syntax']=False
    # Non-exact prose/code quality is retained for review; syntax is not semantic proof.
    return checks


def native_grade(rows,profile):
    if len(rows)!=42:raise ValueError('Native companion must contain seven complete six-run cases')
    seen=set()
    for r in rows:
        for name in ['case','run','generated','elapsed_ns','first_token_ns','accepted','drafts','steps','lookup_steps','finish','prompt_tokens']:
            if type(r[name]) is not int or r[name]<0:raise ValueError('Invalid native numeric field: '+name)
        if type(r['warmup']) is not bool or not 0<r['generated']<=1024 or r['finish'] not in (0,1):raise ValueError('Invalid native finish/usage')
        if r['finish']==0 and r['generated']!=1024:raise ValueError('Invalid output-limit accounting')
        if any(not re.fullmatch('[0-9a-f]{64}',r[name]) for name in ['input_sha256','config_sha256']):raise ValueError('Invalid native identity')
        if any(type(t) is not int or not 0<=t<2**31 for t in r['tokens']):raise ValueError('Invalid output token')
        if r['lookup_steps']>r['steps']:raise ValueError('Invalid lookup accounting')
        key=(r['case'],r['run'])
        if key in seen or key[0] not in range(7) or key[1] not in range(6):raise ValueError('Duplicate/invalid native repetition')
        seen.add(key)
        if r['workload_revision']!='native-serving-v1' or r['profile']!=profile or r['warmup']!=(r['run']==0):raise ValueError('Mismatched native campaign')
        if r['generated']!=len(r['tokens']) or not 0<r['first_token_ns']<=r['elapsed_ns'] or r['elapsed_ns']<=0:raise ValueError('Invalid native timing or usage')
        if not 0<=r['accepted']<=r['drafts'] or (profile=='ar' and (r['drafts'] or r['steps'])):raise ValueError('Invalid candidate accounting')
    for case in range(7):
        selected=[r for r in rows if r['case']==case]
        if len({r['input_sha256'] for r in selected})!=1 or len({r['config_sha256'] for r in selected})!=1:
            raise ValueError('Native input/config identity changed between repetitions')
    return rows



def analyze(native,requests,profile):
    native_grade(native,profile)
    expected={(name,r) for name in [*NAMES,'tool-call','tool-result'] for r in range(6)}
    indexed={(r['case'],r['repetition']):r for r in requests}
    if len(indexed)!=len(requests) or set(indexed)!=expected:raise ValueError('Incomplete/duplicate HTTP repetitions')
    result={}
    for i,name in enumerate(NAMES):
        rows=[r for r in native if r['case']==i]
        for r in rows:
            h=indexed[name,r['run']]
            if h['warmup']!=r['warmup'] or h['usage']['prompt_tokens']!=r['prompt_tokens'] or h['usage']['completion_tokens']!=r['generated']:
                raise ValueError('Native/HTTP usage or warmup mismatch')
        measured=[r for r in rows if not r['warmup']]
        def metric(values):
            value=summary(values)
            if values:value['sample_cv']=statistics.stdev(values)/statistics.mean(values) if len(values)>1 and statistics.mean(values) else 0
            return value
        drafts=sum(r['drafts'] for r in measured);steps=sum(r['steps'] for r in measured);accepted=sum(r['accepted'] for r in measured)
        result[name]=dict(prompt_tokens=measured[0]['prompt_tokens'],output_tokens=[r['generated'] for r in measured],
            finish_reasons=[r['finish'] for r in measured],
            native_ttft_seconds=metric([r['first_token_ns']/1e9 for r in measured]),
            native_elapsed_seconds=metric([r['elapsed_ns']/1e9 for r in measured]),
            native_post_first_token_tps=metric([(r['generated']-1)*1e9/(r['elapsed_ns']-r['first_token_ns']) for r in measured if r['generated']>1 and r['elapsed_ns']>r['first_token_ns']]),
            accepted_candidate_ratio=accepted/drafts if drafts else None,
            accepted_candidates_per_verification=accepted/steps if steps else None,
            lookup_steps=sum(r['lookup_steps'] for r in measured),
            deterministic_tokens=len({tuple(r['tokens']) for r in measured})==1)
    return dict(cases=result,quality_checks_passed=all(all(r['quality'].values()) for r in requests))


def campaign(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
    source=verify(ROOT,a.source_revision,a.source_manifest);identities=artifact_identities(a)
    texts=[(a.workloads/f'{i}.txt').read_text() for i in range(7)]
    native=native_grade([json.loads(l) for l in a.native_report.read_text().splitlines()],a.profile)
    identities.update({str(p):digest(p) for p in [a.native_report,*[a.workloads/f'{i}.txt' for i in range(7)]]})
    command,env=server_launch(a,os.urandom(32).hex());key=(a.output/'api-key').read_text().strip()
    manifest=dict(source=source,profile=a.profile,gpu=a.gpu,artifacts=identities,context_tokens=65536,max_tokens=1024,
                  temperature=0,top_p=.95,seed=0,warmup=1,repetitions=5,workload_revision='serving-profiles-v1')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(passed=False,requests=[],samples=[]);process=None;stop=threading.Event();sampler=None;failures=[]
    try:
        with (a.output/'server.stderr.log').open('x') as log:
            process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=log,text=True)
            # Same readiness protocol/deadline as existing native tool qualification.
            import select
            if not select.select([process.stdout],[],[],180)[0]:raise TimeoutError('No server readiness')
            port=listening_port(process.stdout.readline());client=Client(port,key)
            def sample():
                while not stop.is_set():
                    try:report['samples'].append(resource_sample(process.pid,a.gpu))
                    except Exception as e:failures.append(str(e));return
                    stop.wait(.5)
            sampler=threading.Thread(target=sample);sampler.start()
            for i,text in enumerate(texts):
                path=a.output/f'input-{i}.txt';path.write_text(text)
                count=int(subprocess.check_output([str(a.counter),str(a.model/'tokenizer.json'),str(path)],text=True,timeout=30))
                if any(r['prompt_tokens']!=count for r in native if r['case']==i):raise ValueError('Native/HTTP template mismatch')
                request=dict(model='inkling-mini',messages=[dict(role='user',content=text)],max_tokens=1024,
                             temperature=0,top_p=.95,seed=0,stream=True,stream_options=dict(include_usage=True))
                for repetition in range(6):
                    item=measure(client,request)
                    if item['usage']['prompt_tokens']!=count:raise ValueError('HTTP token count mismatch')
                    item.update(case=NAMES[i],repetition=repetition,warmup=repetition==0,
                                quality=quality(NAMES[i],item['message'],item['finish']))
                    report['requests'].append(item);client.idle()
            # Tool call and tool-result turn: same external function and answer each run.
            for repetition in range(6):
                messages=[dict(role='user',content='Call lookup_record with id ORDER-A-935. Return only the value it gives you.')]
                for turn in range(2):
                    request=dict(model='inkling-mini',messages=messages,tools=[SPEC],max_tokens=1024,
                                 temperature=0,top_p=.95,seed=0,stream=True,stream_options=dict(include_usage=True))
                    count=tool_count(a.counter,a.model,request,a.output/'tool-input.json')
                    item=measure(client,request)
                    call=validate_turn(item['message'],item['finish'],item['usage'],count,
                                       **(dict(record_id='ORDER-A-935') if turn==0 else dict(answer='READY-935')))
                    item.update(case='tool-call' if turn==0 else 'tool-result',repetition=repetition,
                                warmup=repetition==0,quality=dict(exact=True))
                    report['requests'].append(item);client.idle()
                    if turn==0:
                        messages.extend([item['message'],dict(role='tool',tool_call_id=call['id'],content='READY-935')])
            report['final_metrics']=client.idle();stop.set();sampler.join(timeout=20)
            if sampler.is_alive() or failures:raise ValueError('Telemetry failure: '+str(failures))
            process.terminate()
            if process.wait(timeout=45):raise ValueError('Unclean server shutdown')
        for path,identity in identities.items():
            if digest(Path(path))!=identity:raise ValueError('Artifact changed during measurement')
        if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
        report['latencies']={name:{k:summary([r[k] for r in report['requests'] if r['case']==name and not r['warmup']])
                            for k in ['ttft_seconds','elapsed_seconds']} for name in [*NAMES,'tool-call','tool-result']}
        report['analysis']=analyze(native,report['requests'],a.profile)
        if not report['analysis']['quality_checks_passed']:raise ValueError('Automated output quality checks failed; measurements retained')
        report['passed']=True
    except BaseException as e:report['failure']=str(e);raise
    finally:
        stop.set()
        if sampler:sampler.join(timeout=20)
        if process and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=45)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
        if process and process.stdout:process.stdout.close()
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['server','provider','counter','model','output','workloads','native-report']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--profile',choices=['ar','fixed','adaptive'],required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path)
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    for name in ['server','provider','counter','model','workloads','native_report']:setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    if sys.platform!='linux' or not a.gpu.startswith('GPU-'):p.error('Native Linux and explicit GPU UUID required')
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    (a.output/'command.json').write_text(json.dumps(command)+'\n')
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='1800',INKLEBERRY_TEST_LONG_RUN='1'),timeout=1830)
    raise SystemExit(result.returncode)
if __name__=='__main__':main()
