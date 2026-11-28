#!/usr/bin/env python3
"""Explicit Linux assessment. No GPU execution is part of normal library builds."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from corpus import ROOT,sha,CATEGORIES
from score import score, strict_equal
from settings import load as profile_load

# Reuse process/GPU safety infrastructure, never inference internals or reference code.
sys.path.insert(0,str(ROOT/'tools'))
from process_tree import run as owned_run

EVAL=Path(__file__).resolve().parent
MODEL_FILES=('tokenizer.json','model-00001-of-00001.safetensors','mtp.safetensors')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def suite_files():
    paths=[p for p in EVAL.rglob('*') if p.is_file() and not {'build','__pycache__'}&set(p.relative_to(EVAL).parts)]
    return {str(p.relative_to(EVAL)):digest(p) for p in sorted(paths)}


def read_split(root,split,consume_reserve=False):
    if split=='reserve' and not consume_reserve:raise ValueError('Reserve is sealed; explicit --consume-reserve required')
    manifest=json.loads((root/'manifest.json').read_text())
    if type(manifest.get('version')) is not int or manifest['version']!=1:raise ValueError('Unknown corpus format')
    info=manifest['splits'][split]
    if type(info['count']) is not int or info['count']!=(100 if split=='assessment' else 25):raise ValueError('Incomplete cohort')
    if info['file']!=split+'.jsonl':raise ValueError('Invalid split path')
    data=(root/info['file']).read_bytes()
    if sha(data)!=info['sha256']:raise ValueError('Frozen corpus hash mismatch')
    rows=[json.loads(line) for line in data.splitlines()]
    if len(rows)!=info['count'] or len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate or missing tasks')
    if {c:sum(r.get('category')==c for r in rows) for c in CATEGORIES}!={c:len(rows)//5 for c in CATEGORIES}:
        raise ValueError('Incomplete or unbalanced task families')
    for r in rows:
        if (type(r.get('version')) is not int or r['version']!=1 or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',r['id']) or
                not r['id'].startswith(split+'-') or not isinstance(r['prompt'],str) or
                not 0<len(r['prompt'].encode())<=131072 or '\0' in r['prompt']):
            raise ValueError('Invalid task')
        kinds={'arithmetic':'integer','json':'json','code':'code','retrieval':'json','instructions':'exact'}
        if r['kind']!=kinds[r['category']]:raise ValueError('Unknown score contract')
        expected=r['expected']
        if (r['kind']=='integer' and type(expected) is not int or
                r['kind']=='exact' and not isinstance(expected,str) or
                r['kind']=='json' and not isinstance(expected,dict) or
                r['kind']=='code' and (r['language'] not in ('c','python') or not isinstance(r['inputs'],list) or
                    not isinstance(expected,list) or len(expected)!=len(r['inputs']) or
                    any(type(x) is not int for x in expected))):
            raise ValueError('Invalid expected-answer schema')
    return rows,manifest


def jobs(path,tasks):
    with path.open('xb') as f:
        for task in tasks:
            prompt=task['prompt'].encode()
            f.write(task['id'].encode()+b'\n'+str(len(prompt)).encode()+b'\n'+prompt+b'\n')


def receipts(path,tasks,profile_hash,budget):
    rows=[json.loads(line) for line in path.read_bytes().decode('utf-8','strict').splitlines()]
    if (len(rows)!=len(tasks)+3 or rows[0].get('kind')!='header' or type(rows[0].get('version')) is not int or rows[0].get('version')!=1 or
            rows[0].get('profile_sha256')!=profile_hash or rows[0].get('backend')!='artalis.inkleberry' or
            not strict_equal(rows[-1],dict(kind='end',execution_ok=True,cases=len(tasks),status=0))):
        raise ValueError('Incomplete run, wrong profile/provider or invalid terminal receipt')
    if rows[1].get('id')!='_warmup' or rows[1].get('status')!=0 or rows[1].get('finish')!=1:
        raise ValueError('Warm-up failed')
    result=rows[2:-1]
    if [r.get('id') for r in result]!=[t['id'] for t in tasks]:raise ValueError('Missing, duplicate or reordered results')
    for row in result:
        if (row.get('kind')!='result' or type(row.get('status')) is not int or row['status']!=0 or
                type(row.get('generated_tokens')) is not int or not 0<row['generated_tokens']<=budget or
                type(row.get('input_tokens')) is not int or row['input_tokens']<=0 or
                type(row.get('finish')) is not int or row['finish'] not in range(1,7) or
                type(row.get('utf8_replacements')) is not int or row['utf8_replacements']<0 or
                type(row.get('reused_tokens')) is not int or row['reused_tokens']!=0 or
                any(type(row.get(k)) is not int or row[k]<0 for k in ('run_ns','ttft_ns','rss_peak_bytes')) or
                row.get('overflow') is not False):
            raise ValueError('Ordinary request error, invalid token accounting or contaminated context')
    return result


def assess(tasks,results,profile,image):
    scored=[score(t,r,profile['max_output_tokens'],image) for t,r in zip(tasks,results)]
    groups={}
    for category in sorted({t['category'] for t in tasks}):
        subset=[r for r in scored if r['category']==category]
        groups[category]=dict(total=len(subset),passed=sum(r['passed'] for r in subset))
    return dict(execution_complete=True,total=len(scored),passed=sum(r['passed'] for r in scored),
                all_tasks_passed=all(r['passed'] for r in scored),by_category=groups,cases=scored,
                incomplete_outputs=sum(r['finish']!=1 for r in results),
                interpretation='Fresh synthetic instances in five declared families, not a broad intelligence benchmark. '
                               'Execution completeness and task correctness are separate; no quality gate is waived.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','client','provider','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--sandbox-image',required=True)
    p.add_argument('--engine-revision',required=True)
    p.add_argument('--cuda-library-path',default='/usr/local/cuda/lib64')
    p.add_argument('--split',choices=['assessment','reserve'],default='assessment')
    p.add_argument('--consume-reserve',action='store_true');p.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args()
    if sys.platform!='linux':p.error('Native assessment currently targets Linux')
    if not 1<=a.timeout<=3600 or not re.fullmatch('[0-9a-f]{40}',a.engine_revision):p.error('Invalid bound/source revision')
    out=a.output.resolve()
    if out==ROOT or ROOT in out.parents:p.error('Run artifacts must remain outside the checkout')
    tasks,corpus=read_split(a.corpus,a.split,a.consume_reserve)
    profile,profile_hash=profile_load()
    image=subprocess.check_output(['docker','image','inspect',a.sandbox_image,'--format','{{.Id}}'],text=True,timeout=30).strip()
    if not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Sandbox image is not locally available')
    client=a.client.resolve(strict=True);provider=a.provider.resolve(strict=True);model=a.model.resolve(strict=True)
    linked=subprocess.check_output(['ldd',str(client)],text=True,timeout=30)
    matching=re.search(r'libinkleberry_backend\.so(?:\.1)?\s+=>\s+(\S+)',linked)
    if not matching or Path(matching[1]).resolve()!=provider:raise ValueError('Client is not linked to the supplied installed provider')
    source=suite_files()
    manifest=dict(version=1,split=a.split,corpus=corpus,profile=profile,profile_sha256=profile_hash,
                  suite_files=source,engine_source_revision=a.engine_revision,
                  source_association='Operator-attested engine revision; actual installed provider separately hashed, not signed build provenance.',
                  client_sha256=digest(client),provider_sha256=digest(provider),
                  model_sha256={n:digest(model/n) for n in MODEL_FILES},sandbox_image_id=image,
                  gpu_uuid=a.gpu,created_unix=time.time())
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    jobs(out/'prompts.jobs',tasks)
    stop=threading.Event();monitor_errors=[]
    def monitor():
        with (out/'device.jsonl').open('x') as f:
            while not stop.is_set():
                try:
                    value=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
                    f.write(json.dumps(dict(unix=time.time(),sample=value))+'\n');f.flush()
                except (OSError,subprocess.SubprocessError) as error:monitor_errors.append(str(error));return
                stop.wait(5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS=str(a.timeout),INKLEBERRY_TEST_GUARD_STDERR='1')
    library_path=str(provider.parent)+os.pathsep+a.cuda_library_path
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),library_path,str(client),str(model),str(out/'prompts.jobs')]
    (out/'command.json').write_text(json.dumps(command)+'\n')
    def interrupted(signum,frame):raise InterruptedError('Assessment interrupted')
    previous={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGHUP)}
    report=None
    try:
        with (out/'receipts.jsonl').open('x') as stdout,(out/'stderr.log').open('x') as stderr:
            result=owned_run(command,stdout=stdout,stderr=stderr,env=env,timeout=a.timeout+30)
        if result.returncode:raise ValueError('Inference client failed: '+str(result.returncode))
        stop.set();thread.join(timeout=20)
        if thread.is_alive() or monitor_errors:raise ValueError('Device telemetry did not complete')
        results=receipts(out/'receipts.jsonl',tasks,profile_hash,profile['max_output_tokens'])
        report=assess(tasks,results,profile,image)
        if monitor_errors:raise ValueError('Telemetry failed: '+monitor_errors[0])
        if suite_files()!=source or digest(client)!=manifest['client_sha256'] or digest(provider)!=manifest['provider_sha256']:
            raise ValueError('Suite/client/provider changed during assessment')
        if sha((a.corpus/(a.split+'.jsonl')).read_bytes())!=corpus['splits'][a.split]['sha256']:
            raise ValueError('Corpus changed during assessment')
    except (Exception,KeyboardInterrupt) as error:
        report=dict(execution_complete=False,failure=str(error),all_tasks_passed=False)
    finally:
        stop.set();thread.join(timeout=20)
        for s,handler in previous.items():signal.signal(s,handler)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
    if not report['execution_complete']:raise SystemExit(1)
    if not report['all_tasks_passed']:raise SystemExit(2)


if __name__=='__main__':main()
