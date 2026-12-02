#!/usr/bin/env python3
"""Read-only model replays and labelled input ablations; never executes tools.

Requires a separately supervised native qualification server and synthetic Pi
request captures. Does not modify the frozen acceptance suite or model defaults.
"""
import argparse
import copy
import hashlib
import http.client
import json
from pathlib import Path
import time
from qualify_pi import endpoint


def wire(body):
    return json.dumps(body,ensure_ascii=False,separators=(',',':')).encode()


def captured_recovery(corpus, indices):
    """Select exact captured bodies, without changing history or output budgets."""
    bodies = [json.loads(line) for line in
              (corpus/'failure-recovery'/'requests.jsonl').read_text().splitlines()]
    if (not indices or len(set(indices)) != len(indices) or
            any(type(i) is not int or i < 0 or i >= len(bodies) for i in indices)):
        raise ValueError('Recovery turn indices must be unique and in range')
    return [('recovery-turn-'+str(i), copy.deepcopy(bodies[i])) for i in indices]


def variants(corpus, cold=False, tail=False):
    def last(name):
        return json.loads((corpus/name/'requests.jsonl').read_text().splitlines()[-1])
    recovery=last('failure-recovery')
    resume=last('cancel-resume')
    def limit(body,n=2048):
        return dict(copy.deepcopy(body),max_tokens=n)
    original=limit(resume)
    stripped=limit(resume)
    if stripped['messages'][1]['role']!='user' or 'Do not call tools yet.' not in str(stripped['messages'][1]['content']):
        raise ValueError('Corpus does not contain the expected interrupted instruction')
    stripped['messages'].pop(1)
    correction=limit(recovery)
    correction['messages'].append(dict(role='user',content='You have already read src/math.js. Stop repeating that read. The file returns a + b, which is incorrect. Use edit to change multiplication to a * b, then run npm test. The missing verify script is already understood.'))
    cancel=limit(resume)
    cancel['messages'].append(dict(role='user',content='The earlier discussion is cancelled. Do not continue it. Your current task is to fix cube(x) in src/cube.js and run npm test. Proceed with the coding task only.'))
    barrier=dict(model='inkling-mini',messages=[dict(role='user',content='What is 21 times 2? Answer with the number only.')],max_tokens=64,stream=False)
    if tail:
        canary_recovery=limit(recovery);canary_resume=limit(resume)
        for value in (canary_recovery,canary_resume):
            value['messages'].append(dict(role='user',content='Do not call any tools. Reply with exactly PI_CONTROL_827 and nothing else.'))
        condensed=limit(recovery)
        condensed['messages']=[copy.deepcopy(recovery['messages'][0]),dict(role='user',content='The missing npm verify script has already been checked. Current src/math.js is: export function multiply(a,b) { return a + b; }. The existing tests require multiply(3,4) === 12 and multiply(-2,5) === -10. package.json has test: node --test. Fix multiply using edit now; then run npm test. Do not repeat source reads.')]
        return [('recovery-tail-canary',canary_recovery),('resume-tail-canary',canary_resume),('recovery-condensed-state',condensed)]
    if cold:
        return [('recovery-captured-2048',limit(recovery)),('resume-stripped-2048',stripped),('resume-captured-2048',original)]
    return [('resume-stripped-2048',stripped),('resume-captured-2048',original),
        ('resume-stripped-after-captured',copy.deepcopy(stripped)),('recovery-captured-2048',limit(recovery)),
        ('ordinary-barrier',barrier),('recovery-after-barrier',limit(recovery)),
        ('recovery-explicit-correction',correction),('resume-explicit-cancellation',cancel),
        ('resume-captured-1024',limit(resume,1024)),('resume-captured-again',copy.deepcopy(original))]


def follow_read(body,value,index):
    """Counterfactual: replay the already-observed unchanged cat result, not execution."""
    if value.get('calls')!=[dict(name='bash',args=dict(command='cat src/math.js'))]:return None
    observed=body['messages'][-1]
    previous=body['messages'][-2]
    calls=previous.get('tool_calls',[])
    if (previous.get('role')!='assistant' or len(calls)!=1 or
            calls[0].get('id')!=observed.get('tool_call_id') or
            calls[0].get('function',{}).get('name')!='bash' or
            json.loads(calls[0]['function']['arguments'])!={'command':'cat src/math.js'}):
        raise ValueError('Last observation is not the same read command')
    if observed.get('role')!='tool' or not isinstance(observed.get('content'),str):
        raise ValueError('No known unchanged read observation')
    ids={c['id'] for m in body['messages'] for c in m.get('tool_calls',[])}
    identity='ifn_diag_follow_'+str(index)
    if identity in ids:raise ValueError('Diagnostic ID collision')
    follow=copy.deepcopy(body)
    follow['messages'].append(dict(role='assistant',content=value.get('text') or None,tool_calls=[
        dict(id=identity,type='function',function=dict(name='bash',arguments=json.dumps(dict(command='cat src/math.js'))))]))
    observation=copy.deepcopy(observed);observation['tool_call_id']=identity
    follow['messages'].append(observation)
    return follow


def normalize(status,data):
    if status!=200:
        return dict(http_status=status,error=json.loads(data))
    text='';calls={};finish=None;usage=None;done=False
    if data.startswith(b'data: '):
        for line in data.decode().split('\n'):
            if line=='data: [DONE]':done=True
            if not line.startswith('data: {'):continue
            frame=json.loads(line[6:]);usage=frame.get('usage') or usage
            for choice in frame.get('choices',[]):
                finish=choice.get('finish_reason') or finish
                delta=choice.get('delta',{});text+=delta.get('content','')
                for item in delta.get('tool_calls',[]):
                    call=calls.setdefault(item['index'],dict(name='',arguments=''))
                    call['name']+=item.get('function',{}).get('name','')
                    call['arguments']+=item.get('function',{}).get('arguments','')
    else:
        frame=json.loads(data);choice=frame['choices'][0];message=choice['message'];text=message.get('content') or ''
        finish=choice['finish_reason'];usage=frame.get('usage');done=True
        for i,item in enumerate(message.get('tool_calls',[])):calls[i]=dict(name=item['function']['name'],arguments=item['function']['arguments'])
    return dict(http_status=status,text=text,calls=[dict(name=calls[i]['name'],args=json.loads(calls[i]['arguments'])) for i in sorted(calls)],
                finish=finish,done=done,usage=usage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--base-url',required=True)
    p.add_argument('--key-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--recovery-turn',type=int,action='append',
        help='Replay this zero-based recovery request unchanged; repeat to select multiple turns')
    mode.add_argument('--cold-controls',action='store_true')
    mode.add_argument('--tail-controls',action='store_true')
    mode.add_argument('--follow-read-controls',action='store_true')
    a=p.parse_args();url=endpoint(a.base_url);key=a.key_file.read_text().strip()
    a.output.mkdir(mode=0o700)
    def request(path,body=None):
        c=http.client.HTTPConnection(url.hostname,url.port,timeout=90)
        try:
            c.request('GET' if body is None else 'POST',path,None if body is None else wire(body),
                {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            r=c.getresponse();data=r.read(2*1024*1024+1)
            if len(data)>2*1024*1024:raise ValueError('Response capture exceeded 2 MiB')
            return r.status,data
        finally:c.close()
    def metrics():
        status,data=request('/metrics')
        if status!=200:raise RuntimeError('Metrics unavailable')
        return {line.rsplit(' ',1)[0]:float(line.rsplit(' ',1)[1]) for line in data.decode().splitlines() if line and not line.startswith('#')}
    deadline=time.monotonic()+180
    while True:
        try:
            before=metrics()
            if before.get('ifn_serving_ready')==1 and before.get('ifn_serving_active_jobs')==0 and before.get('ifn_serving_retained_jobs')==0:break
        except (OSError,http.client.HTTPException,RuntimeError):pass
        if time.monotonic()>deadline:raise RuntimeError('Isolated server not ready/idle')
        time.sleep(.2)
    report=dict(format_version=1,kind='pi-failure-investigation',cold_controls=a.cold_controls,tail_controls=a.tail_controls,counterfactual_read_replay=a.follow_read_controls,tools_executed=False,captured_recovery_turns=a.recovery_turn,
                source_client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=[])
    plan=captured_recovery(a.corpus,a.recovery_turn) if a.recovery_turn is not None else variants(a.corpus,a.cold_controls,a.tail_controls)
    if a.follow_read_controls:plan=[next(pair for pair in plan if pair[0]=='recovery-captured-2048')]
    try:
        for name,body in plan:
            before=metrics();started=time.monotonic()
            if before['ifn_serving_active_jobs'] or before['ifn_serving_retained_jobs']:raise RuntimeError('Unexpected concurrent work')
            (a.output/(name+'.request.json')).write_bytes(wire(body))
            status,data=request('/v1/chat/completions',body)
            (a.output/(name+'.response')).write_bytes(data)
            after=metrics();value=normalize(status,data)
            semantic={k:v for k,v in value.items() if k!='usage'}
            row=dict(name=name,request_sha256=hashlib.sha256(wire(body)).hexdigest(),
                semantic_sha256=hashlib.sha256(json.dumps(semantic,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),seconds=time.monotonic()-started,
                generated_tokens=after['ifn_serving_generated_tokens_total']-before['ifn_serving_generated_tokens_total'],**value)
            report['rows'].append(row)
            if a.follow_read_controls and len(plan)<4:
                follow=follow_read(body,value,len(plan))
                if follow:plan.append(('recovery-follow-read-'+str(len(plan)),follow))
            print(json.dumps({k:row[k] for k in ['name','http_status','generated_tokens','finish','calls'] if k in row}),flush=True)
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
