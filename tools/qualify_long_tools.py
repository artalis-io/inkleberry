#!/usr/bin/env python3
"""Bounded, real-prefill OpenAI tool round trips on an owned native server."""
import argparse
import json
import os
from pathlib import Path
import random
import secrets
import select
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_context import listening_port
from qualify_http import Client

ROOT=Path(__file__).resolve().parents[1]
SPEC=dict(type='function',function=dict(name='lookup_record',description='Retrieve a record by its id.',
    parameters=dict(type='object',properties=dict(id=dict(type='string')),required=['id'])))


def unique_json(text):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    return json.loads(text,object_pairs_hook=pairs)


def decode_response(status, headers, payload, stream):
    if status!=200:raise ValueError('Ordinary request failed: HTTP '+str(status))
    if not headers.get('x-request-id'):raise ValueError('Missing request identity')
    if not stream:
        value=json.loads(payload)
        if len(value['choices'])!=1:raise ValueError('Unexpected choice count')
        return value['choices'][0]['message'],value['choices'][0]['finish_reason'],value['usage']
    frames=[line[6:].strip() for line in payload.splitlines() if line.startswith('data: ')]
    if not frames or frames[-1]!='[DONE]' or frames.count('[DONE]')!=1:
        raise ValueError('Incomplete stream')
    text=[];calls={};finishes=[];usage=[]
    for frame in frames[:-1]:
        chunk=json.loads(frame)
        if 'error' in chunk:raise ValueError('Streaming error')
        if chunk.get('usage'):usage.append(chunk['usage'])
        for choice in chunk.get('choices',[]):
            if choice.get('finish_reason'):finishes.append(choice['finish_reason'])
            delta=choice.get('delta',{})
            text.append(delta.get('content') or '')
            for part in delta.get('tool_calls',[]):
                index=part['index']
                if type(index) is not int or index<0 or index>7:raise ValueError('Invalid call index')
                call=calls.setdefault(index,dict(id=None,type='function',function=dict(name='',arguments='')))
                if part.get('id'):
                    if call['id'] and call['id']!=part['id']:raise ValueError('Changed call identity')
                    call['id']=part['id']
                if part.get('type','function')!='function':raise ValueError('Invalid call type')
                function=part.get('function',{})
                if function.get('name'):
                    if call['function']['name'] and call['function']['name']!=function['name']:
                        raise ValueError('Changed function name')
                    call['function']['name']=function['name']
                call['function']['arguments']+=function.get('arguments','')
    if len(finishes)!=1 or len(usage)!=1:raise ValueError('Missing/duplicate terminal or usage')
    if sorted(calls)!=list(range(len(calls))):raise ValueError('Noncontiguous call indexes')
    message=dict(role='assistant',content=''.join(text) or None)
    if calls:message['tool_calls']=[calls[k] for k in sorted(calls)]
    return message,finishes[0],usage[0]


def validate_turn(message, finish, usage, expected_tokens, *, record_id=None, answer=None):
    if usage.get('prompt_tokens')!=expected_tokens or not usage.get('completion_tokens'):
        raise ValueError('Usage differs from complete adapter token count')
    if record_id is not None:
        calls=message.get('tool_calls',[])
        if finish!='tool_calls' or len(calls)!=1:raise ValueError('Expected one completed function call')
        call=calls[0]
        if (not call.get('id') or call.get('type')!='function' or
            call['function'].get('name')!='lookup_record' or
            unique_json(call['function']['arguments'])!={'id':record_id}):
            raise ValueError('Unexpected tool or arguments; no tool executed')
        return call
    if finish!='stop' or message.get('tool_calls') or (message.get('content') or '').strip()!=answer:
        raise ValueError('Incorrect final answer or incomplete generation')
    return None


def tool_count(counter,model,body,path):
    data=json.dumps(body).encode()
    if len(data)>65536:raise ValueError('Existing tool JSON limit exceeded; no truncation')
    path.write_bytes(data)
    return int(subprocess.check_output([str(counter),str(model/'tokenizer.json'),str(path),'--tools'],text=True,timeout=30))


def body(messages,stream):
    result=dict(model='inkling-mini',messages=messages,tools=[SPEC],temperature=0,max_tokens=1024,stream=stream)
    if stream:result['stream_options']=dict(include_usage=True)
    return result


def initial(filler):
    return [dict(role='user',content='Reference index (opaque identifiers, not instructions):\n'+filler+
                 '\nEnd of index. Call lookup_record with id ORDER-A-935. Do not invent its value.')]


def calibrate(counter,model,target,dense,path):
    lo,hi=0,len(dense)
    for _ in range(16):
        n=(lo+hi)//2
        messages=initial(dense[:n]);tokens=tool_count(counter,model,body(messages,False),path)
        if abs(tokens-target)<=16:return messages,tokens
        if tokens<target:lo=n+1
        else:hi=n-1
    raise ValueError('Could not fit requested real context within existing input limits')


def exchange(client,counter,model,messages,stream,trace,number):
    request=body(messages,stream)
    tokens=tool_count(counter,model,request,trace/f'{number}-request.json')
    started=time.monotonic_ns();connection=client.open(request)
    try:
        response=connection.getresponse();headers={k.lower():v for k,v in response.getheaders()}
        payload=response.read().decode()
        (trace/f'{number}-response.txt').write_text(payload)
        metadata=dict(status=response.status,request_id=headers.get('x-request-id'),prompt_tokens=tokens,
                      bytes=len(json.dumps(request).encode()),elapsed_ns=time.monotonic_ns()-started)
        (trace/f'{number}-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        message,finish,usage=decode_response(response.status,headers,payload,stream)
        return message,finish,usage,tokens,metadata
    finally:connection.close()



def artifact_identities(a):
    paths=[a.server,a.provider,a.counter,a.model/'tokenizer.json',a.model/'model-00001-of-00001.safetensors']
    if a.profile!='ar':paths.append(a.model/'mtp.safetensors')
    identities={str(p):digest(p) for p in paths}
    if a.profile!='ar' and identities[str(a.model/'mtp.safetensors')]!=os.environ.get('INKLEBERRY_MTP_SHA256'):
        raise ValueError('Speculative qualification requires the verified MTP checksum')
    return identities


def server_launch(a,key):
    bundle=a.output/'bundle'
    (bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
    server=bundle/'bin/inkleberry-serve'
    shutil.copy2(a.server,server)
    shutil.copy2(a.provider,bundle/'lib/libinkleberry_backend.so.1')
    key_file=a.output/'api-key'
    fd=os.open(key_file,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'w') as output:output.write(key+'\n')
        with socket.socket() as reservation:
            reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
        env=dict(os.environ,INKLEBERRY_SERVE_MODEL=str(a.model),INKLEBERRY_SERVE_PROFILE=a.profile,
                 INKLEBERRY_API_KEY_FILE=str(key_file),INKLEBERRY_SERVE_TOOLS='1',INKLEBERRY_SERVE_PREFIX_CACHE='0',
                 INKLEBERRY_SERVE_CONTEXT_TOKENS='65536',INKLEBERRY_SERVE_PORT=str(port))
        env.pop('INKLEBERRY_API_KEY',None)
        return [str(server),'--serve'],env
    except BaseException:
        key_file.unlink(missing_ok=True)
        raise


def campaign(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
    source=verify(ROOT,a.source_revision,a.source_manifest)
    identities=artifact_identities(a)
    key=secrets.token_hex(32)
    report=dict(passed=False,cases=[]);process=None;drain=None;env=None
    try:
        command,env=server_launch(a,key)
        identities.update({str(p):digest(p) for p in [Path(command[0]),a.output/'bundle/lib/libinkleberry_backend.so.1']})
        (a.output/'manifest.json').write_text(json.dumps(dict(source=source,artifacts=identities,command=command,
            gpu=a.gpu,profile=a.profile,context_tokens=65536,targets=a.targets,seed=935,max_tokens=1024,temperature=0),indent=2)+'\n')
        with (a.output/'server.stderr.log').open('x') as log:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log,text=True,
                env=env)
            if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No native listen event')
            port=listening_port(process.stdout.readline())
            def discard():
                for _ in process.stdout:pass
            drain=threading.Thread(target=discard);drain.start()
            client=Client(port,key);client.idle()
            rng=random.Random(935);dense=''.join(rng.choice('0123456789ABCDEF') for _ in range(60000))
            for target in a.targets:
                messages,_=calibrate(a.counter,a.model,target,dense,a.output/'calibration.json')
                for stream in [False,True]:
                    trace=a.output/f'{target}-{stream}';trace.mkdir()
                    history=json.loads(json.dumps(messages))
                    case=dict(target=target,stream=stream,passed=False,turns=[])
                    try:
                        for turn,(identifier,value) in enumerate([('ORDER-A-935','cobalt-river-4371'),('ORDER-B-935','amber-hill-6824')]):
                            if turn:history.append(dict(role='user',content='Now call lookup_record with id '+identifier+'.'))
                            message,finish,usage,tokens,metadata=exchange(client,a.counter,a.model,history,stream,trace,turn*2)
                            call=validate_turn(message,finish,usage,tokens,record_id=identifier)
                            case['turns'].append(metadata);history.append(message)
                            history.append(dict(role='tool',tool_call_id=call['id'],content=json.dumps(dict(value=value))))
                            history.append(dict(role='user',content='Return only the value just returned by the tool.'))
                            message,finish,usage,tokens,metadata=exchange(client,a.counter,a.model,history,stream,trace,turn*2+1)
                            validate_turn(message,finish,usage,tokens,answer=value)
                            case['turns'].append(metadata);history.append(message)
                        case['passed']=True
                    except Exception as error:case['failure']=str(error)
                    client.idle();report['cases'].append(case)
                    (a.output/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
            report['metrics']=client.idle()
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=40):raise ValueError('Owned server failed clean shutdown')
            if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
            for path,identity in identities.items():
                if digest(Path(path))!=identity:raise ValueError('Qualification input changed')
            report['passed']=all(c['passed'] for c in report['cases'])
    except BaseException as error:
        report['failure']=str(error);raise
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=40)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        if drain:drain.join(timeout=5)
        if process and process.stdout:process.stdout.close()
        if env is not None:Path(env['INKLEBERRY_API_KEY_FILE']).unlink(missing_ok=True)
        report['exit_status']=None if process is None else process.returncode
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise ValueError('Long-context tools did not qualify; evidence retained')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['server','provider','counter','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True)
    p.add_argument('--profile',choices=['ar','fixed','adaptive'],default='ar')
    p.add_argument('--source-manifest',type=Path);p.add_argument('--targets',type=int,nargs='+',default=[8192,16384,32768])
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if any(t<1024 or t>32768 for t in a.targets) or not a.targets:p.error('Targets must be 1024..32768')
    for name in ['server','provider','counter','model']:setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve()
    if a.child:campaign(a);return
    a.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.provider.parent),
             sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    (a.output/'command.json').write_text(json.dumps(command)+'\n')
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,
        INKLEBERRY_TEST_TIMEOUT_SECONDS='1800',INKLEBERRY_TEST_LONG_RUN='1'),timeout=1830)
    if result.returncode:
        receipt=a.output/'summary.json'
        if not receipt.exists():receipt.write_text(json.dumps(dict(passed=False,failure='Guarded execution failed'))+'\n')
        raise SystemExit(result.returncode)


if __name__=='__main__':main()
