#!/usr/bin/env python3
"""Independent Pi long-context grader. Never imported into the agent sandbox."""
import json
from pathlib import Path
import subprocess
from qualify_long_tools import unique_json

SPECS=Path(__file__).parent/'pi/long_context_cases.json'


def fixture(spec):
    seed=spec['seed'];text=[]
    for _ in range(spec['filler_chars']):
        seed=(seed*1664525+1013904223)&0xffffffff
        text.append('0123456789ABCDEF'[seed>>28])
    text=''.join(text);rows=[text[i:i+100] for i in range(0,len(text),100)]
    rows.insert(len(rows)//3,'RECORD_A='+spec['a'])
    rows.insert(2*len(rows)//3,'RECORD_B='+spec['b'])
    return '\n'.join(rows)+'\n'


def text(message):
    return ''.join(p.get('text','') for p in message.get('content',[]) if p.get('type')=='text').strip()


def audit(body):
    pending={};seen=set();names={t['function']['name'] for t in body.get('tools',[])}
    if names!={'read'}:raise ValueError('Unexpected exposed tools')
    for m in body['messages']:
        if m['role']!='tool' and pending:raise ValueError('Unresolved tool call')
        for call in m.get('tool_calls',[]):
            if m['role']!='assistant' or call['id'] in seen or call['function']['name']!='read':
                raise ValueError('Bad tool identity')
            seen.add(call['id']);pending[call['id']]=call['function']['name']
        if m['role']=='tool':
            if m.get('tool_call_id') not in pending:raise ValueError('Uncorrelated tool result')
            pending.pop(m['tool_call_id'])
    if pending:raise ValueError('Missing tool result')


def verify_case(spec,first,final,requests,http,expected_file):
    if final[:len(first)]!=first:raise ValueError('Reopened conversation lost or changed history')
    a=[m for m in first if m['role']=='assistant']
    b=[m for m in final if m['role']=='assistant']
    if len(a)!=2 or len(b)!=3 or any(m.get('stopReason')!='stop' for m in [a[-1],b[-1]]):
        raise ValueError('Expected one read, an answer and a reopened answer')
    if text(a[-1])!=spec['a'] or unique_json(text(b[-1]))!={'RECORD_A':spec['a'],'RECORD_B':spec['b']}:
        raise ValueError('Incorrect retrieval after read/reopen')
    calls=[p for m in first if m['role']=='assistant' for p in m.get('content',[]) if p.get('type')=='toolCall']
    results=[m for m in final if m['role']=='toolResult']
    if len(calls)!=1 or len(results)!=1 or calls[0]['name']!='read' or results[0].get('toolName')!='read' or results[0].get('isError'):
        raise ValueError('Missing, repeated or failed real read tool')
    tool_text=''.join(p.get('text','') for p in results[0].get('content',[]) if p.get('type')=='text')
    if calls[0]['id']!=results[0]['toolCallId'] or expected_file not in tool_text:
        raise ValueError('Tool result is uncorrelated or truncated')
    if len(requests)!=3 or len(http)!=3 or any(r['status']!=200 or not r.get('request_id') for r in http):
        raise ValueError('Unexpected request count or HTTP failure')
    if len({r['request_id'] for r in http})!=3:raise ValueError('Duplicate request identity')
    previous=[]
    for body in requests:
        audit(body)
        if body['messages'][:len(previous)]!=previous:raise ValueError('Outgoing history was rewritten')
        previous=body['messages']
    return b


def grade(output,counter,tokenizer,client_exit):
    output=Path(output);root=output/'state/run'
    specs=json.loads(SPECS.read_text())['cases']
    client=json.loads((root/'report.json').read_text()) if (root/'report.json').exists() else {}
    reports=[]
    for spec in specs:
        item=dict(id=spec['id'],passed=False)
        try:
            folder=root/spec['id'];expected=fixture(spec)
            if (output/'project'/spec['id']/'records.txt').read_text()!=expected:raise ValueError('Fixture changed')
            first=json.loads((folder/'first-messages.json').read_text())
            final=json.loads((folder/'reopened-messages.json').read_text())
            requests=[json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
            http=[json.loads(line) for line in (folder/'http.jsonl').read_text().splitlines()]
            assistants=verify_case(spec,first,final,requests,http,expected)
            actual=[]
            for index,(body,assistant) in enumerate(zip(requests,assistants)):
                path=folder/f'count-{index}.json';path.write_text(json.dumps(body))
                count=int(subprocess.check_output([str(counter),str(tokenizer),str(path),'--tools'],text=True,timeout=30))
                usage=assistant.get('usage',{})
                if usage.get('input')!=count or usage.get('cacheRead',0)!=0:raise ValueError('Native usage/template count mismatch')
                actual.append(count)
            if min(actual[1:])<spec['minimum_tokens']:raise ValueError('Real long context was not reached')
            item.update(passed=True,prompt_tokens=actual,request_ids=[x['request_id'] for x in http])
        except Exception as error:item['failure']=str(error)
        reports.append(item)
    ids=[c.get('id') for c in client.get('cases',[])]
    passed=(client_exit==0 and client.get('passed') is True and ids==[s['id'] for s in specs] and all(r['passed'] for r in reports))
    result=dict(passed=passed,cases=reports,client_exit=client_exit)
    (output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
