#!/usr/bin/env python3
"""Optional checkpoint-template audit of captured Pi requests; no GPU execution.

Jinja2 is an optional diagnostic dependency, never a build/runtime prerequisite.
Use the operator-reviewed external checkpoint template and tokenizer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests-dir',type=Path,required=True)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--driver',type=Path,required=True)
    p.add_argument('--cli',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    if tuple(map(int,jinja2.__version__.split('.'))) < (3,1,6):
        p.error('Optional diagnostic requires Jinja2 >= 3.1.6')
    source=a.template.read_text().replace('{%- generation -%}','').replace('{%- endgeneration -%}','')
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    # Match Transformers' tojson override, not Jinja's HTML-escaping filter.
    env.filters['tojson']=lambda value,ensure_ascii=False,indent=None,separators=None,sort_keys=False:json.dumps(
        value,ensure_ascii=ensure_ascii,indent=indent,separators=separators,sort_keys=sort_keys)
    def fail(message):raise ValueError(message)
    env.globals['raise_exception']=fail
    template=env.from_string(source)
    rows=[]
    for file in sorted(a.requests_dir.glob('*/requests.jsonl')):
        for index,line in enumerate(file.read_text().splitlines()):
            body=json.loads(line)
            entry=dict(case=file.parent.name,request=index+1,matched=False,
                       request_sha256=hashlib.sha256(line.encode()).hexdigest())
            rows.append(entry)
            if '<|' in line:
                entry['not_compared']='literal controls require segmented-token reference'
                continue
            messages=json.loads(json.dumps(body['messages']))
            for message in messages:
                if message['role']=='developer':message['role']='system'
                for call in message.get('tool_calls',[]):
                    call['function']['arguments']=json.loads(call['function']['arguments'])
            prompt=template.render(messages=messages,tools=body.get('tools'),reasoning_effort=0)
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);(root/'body').write_text(line);(root/'ids').write_text('')
                actual=json.loads(subprocess.check_output([str(a.driver.resolve()),str(root/'body'),str(root/'ids'),
                    'normal',str(a.tokenizer.resolve())],text=True,timeout=30))
                expected=json.loads(subprocess.check_output([str(a.cli.resolve()),'tokenize',str(a.tokenizer.resolve()),prompt],text=True,timeout=30))
                tokens=actual['prompt_tokens']
                entry.update(prepared_status=actual['prepared_status'],tokens=len(tokens),reference_tokens=len(expected),
                             matched=actual['prepared_status']==0 and tokens==expected)
                if not entry['matched']:
                    entry['first_difference']=next((i for i,(x,y) in enumerate(zip(tokens,expected)) if x!=y),min(len(tokens),len(expected)))
    report=dict(passed=bool(rows) and all(row['matched'] for row in rows),jinja_version=jinja2.__version__,
        template_sha256=hashlib.sha256(a.template.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),entries=rows)
    with a.output.open('x') as out:json.dump(report,out,indent=2);out.write('\n')
    print(json.dumps(dict(passed=report['passed'],requests=len(rows),matched=sum(row['matched'] for row in rows))))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
