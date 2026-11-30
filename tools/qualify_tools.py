#!/usr/bin/env python3
"""Isolated native HTTP tool-call/result qualification; never executes model code."""
import argparse,hashlib,http.client,json,os,re,secrets,signal,socket,subprocess,sys,tempfile,time
from pathlib import Path
from process_tree import run

def request_http(port,key,body=None,path='/v1/chat/completions'):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=60)
    try:
        c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),
                  {'Content-Type':'application/json','Authorization':'Bearer '+key})
        r=c.getresponse();data=r.read()
        if r.status!=200:raise RuntimeError('HTTP status '+str(r.status)+': '+data.decode()[:300])
        return data
    finally:c.close()

def numeric_answer(text,expected):
    return re.fullmatch(r'(?:The (?:result|answer) is )?(?:\*\*)?'+re.escape(expected)+r'(?:\*\*)?\.?',text.strip(),re.IGNORECASE) is not None

def child(a):
    report=dict(passed=False,client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source=json.loads((a.bundle/'SERVING.json').read_text()),events=[])
    a.output.mkdir(parents=True,exist_ok=False)
    path=a.output/'report.json';path.write_text(json.dumps(report,indent=2)+'\n')
    binary=a.bundle/'bin/inkleberry-serve'
    report['server_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
    report['provider_sha256']=hashlib.sha256((a.bundle/'lib/libinkleberry_backend.so.1').read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='ifn-tool-credentials-') as tmp:
        keyfile=Path(tmp)/'api-key';key=secrets.token_urlsafe(32);keyfile.write_text(key);keyfile.chmod(0o600)
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={k:v for k,v in os.environ.items() if not k.startswith(('INKLEBERRY_SERVE_','INKLEBERRY_API_KEY','NOTIFY_SOCKET','WATCHDOG_','CREDENTIALS_DIRECTORY'))}
        env.update(INKLEBERRY_SERVE_TOOLS='1',INKLEBERRY_SERVE_MODEL=str(a.model),INKLEBERRY_SERVE_PORT=str(port),
            INKLEBERRY_API_KEY_FILE=str(keyfile),INKLEBERRY_TOKENIZER_SHA256=a.tokenizer_sha256,
            INKLEBERRY_WEIGHTS_SHA256=a.weights_sha256)
        started=time.monotonic()
        with (a.output/'server.log').open('x') as log:
            server=subprocess.Popen([str(binary),'--serve'],env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while time.monotonic()-started<300:
                    if server.poll() is not None:raise RuntimeError('Server exited at startup; inspect server.log')
                    if ('{"port":'+str(port)+'}') in (a.output/'server.log').read_text():
                        request_http(port,key,path='/health/ready');break
                    time.sleep(.2)
                else:raise RuntimeError('Native server startup timeout')
                report['startup_seconds']=time.monotonic()-started
                tool=dict(type='function',function=dict(name='calculator',description='Calculate an exact integer arithmetic expression.',
                    parameters=dict(type='object',properties=dict(expression=dict(type='string')),required=['expression'],additionalProperties=False)))
                for stream in (False,True):
                    body=dict(model='inkling-mini',messages=[dict(role='user',content='Use the calculator tool exactly once with expression "19*23+7*11". After receiving its result, answer with that number only.')],
                        tools=[tool],tool_choice='auto',temperature=0,max_tokens=512,stream=stream)
                    if stream:body['stream_options']=dict(include_usage=True)
                    raw=request_http(port,key,body)
                    if stream:
                        if not raw.endswith(b'data: [DONE]\n\n'):raise RuntimeError('Missing successful SSE terminal')
                        calls={};content='';finish=None
                        for line in raw.decode().splitlines():
                            if not line.startswith('data: {'):continue
                            f=json.loads(line[6:])
                            if not f['choices']:continue
                            choice=f['choices'][0];delta=choice['delta'];content+=delta.get('content','')
                            finish=choice['finish_reason'] or finish
                            for call in delta.get('tool_calls',[]):
                                acc=calls.setdefault(call['index'],dict(type='function',function=dict(name='',arguments='')))
                                if 'id' in call:acc['id']=call['id']
                                acc['function']['name']+=call['function'].get('name','')
                                acc['function']['arguments']+=call['function'].get('arguments','')
                        message=dict(role='assistant',content=content,tool_calls=[calls[i] for i in sorted(calls)])
                    else:
                        choice=json.loads(raw)['choices'][0];message=choice['message'];finish=choice['finish_reason']
                    if finish!='tool_calls' or len(message.get('tool_calls',[]))!=1:raise RuntimeError('Expected one real tool call')
                    call=message['tool_calls'][0];fn=call['function'];arguments=json.loads(fn['arguments'])
                    if fn['name']!='calculator' or set(arguments)!={'expression'} or ''.join(arguments['expression'].split()) not in ('19*23+7*11','(19*23)+(7*11)'):
                        raise RuntimeError('Unexpected calculator arguments')
                    follow=dict(body,stream=False,messages=body['messages']+[message,dict(role='tool',tool_call_id=call['id'],content='514')])
                    follow.pop('stream_options',None)
                    answer=json.loads(request_http(port,key,follow))['choices'][0]
                    if answer['finish_reason']!='stop' or not numeric_answer(answer['message']['content'],'514'):raise RuntimeError('Incorrect tool-result answer')
                    report['events'].append(dict(stream=stream,tool=fn['name'],call_id=call['id'],result='514',answer=answer['message']['content'],finish=answer['finish_reason']))
                ordinary=dict(model='inkling-mini',messages=[dict(role='user',content='What is 2 + 2? Answer with the number only.')],temperature=0,max_tokens=128)
                for name,request in [('ordinary-after-tools',ordinary),('tool-choice-none',dict(ordinary,tools=[tool],tool_choice='none'))]:
                    choice=json.loads(request_http(port,key,request))['choices'][0]
                    if choice['finish_reason']!='stop' or not numeric_answer(choice['message']['content'],'4') or choice['message'].get('tool_calls'):
                        raise RuntimeError('Text compatibility probe failed: '+name)
                    report['events'].append(dict(probe=name,answer=choice['message']['content'],passed=True))
                metrics=request_http(port,key,path='/metrics').decode()
                report['metrics']={line.rsplit(' ',1)[0]:float(line.rsplit(' ',1)[1]) for line in metrics.splitlines() if line and not line.startswith('#')}
                report['passed']=True
            finally:
                if server.poll() is None:
                    server.send_signal(signal.SIGTERM)
                    try:server.wait(timeout=45)
                    except subprocess.TimeoutExpired:server.kill();server.wait(timeout=10)
                report['server_exit']=server.returncode
                report['duration_seconds']=time.monotonic()-started
                report['passed']=report['passed'] and server.returncode==0
                path.write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError('Tool qualification failed')
    print(json.dumps(dict(passed=True,report=str(path))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--tokenizer-sha256',required=True);p.add_argument('--weights-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--child',action='store_true')
    a=p.parse_args()
    if not os.environ.get('INKLEBERRY_TEST_GPU_UUID') or os.environ.get('CUDA_VISIBLE_DEVICES')!=os.environ['INKLEBERRY_TEST_GPU_UUID']:
        p.error('Run through the approved idle-GPU guard')
    a.bundle=a.bundle.resolve();a.model=a.model.resolve();a.output=a.output.resolve()
    if a.child:child(a)
    else:raise SystemExit(run([sys.executable,__file__,'--child',*sys.argv[1:]],timeout=600).returncode)
if __name__=='__main__':main()
