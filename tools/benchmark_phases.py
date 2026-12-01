#!/usr/bin/env python3
"""Observed prefill/post-prefill phases and naturally terminated sustained outputs."""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_http import resource_sample,summary
ROOT=Path(__file__).resolve().parents[1]
KINDS=('copy','code','prose');TARGETS=(0,8192,32768)
COPY='\n'.join(f'entry_{i:02d}: amber cedar maple quartz.' for i in range(64))
TASKS={
 'copy':'Copy every line between BEGIN_COPY and END_COPY exactly, in order. Return only those 64 lines, no fences or commentary.\nBEGIN_COPY\n'+COPY+'\nEND_COPY',
 'code':'Write all 48 C11 functions named f00 through f47 inclusive. Each function has signature int fNN(void) and returns its numeric index as a decimal integer (f00 returns 0, f47 returns 47). One function per line, no comments, includes, main, macros or explanation. Do not abbreviate or omit any function.',
 'prose':'Write eight detailed paragraphs describing an autumn morning in a small town, from dawn to noon. Aim for 80 words per paragraph. Cover the sky, streets, homes, bakery, park, river, market and the approaching afternoon in that order. No title, dialogue, lists or commentary; give the complete description, not a summary.'}
PADDING='Background data record: cedar maple stone.\n'


def count(counter,tokenizer,path):
 return int(subprocess.check_output([str(counter),str(tokenizer),str(path)],text=True,timeout=30))


def prepare(counter,tokenizer,directory):
 directory.mkdir(parents=True,exist_ok=False);cases=[]
 for kind in KINDS:
  for target in TARGETS:
   path=directory/f'{kind}-{target}.txt'
   def write(n):
    path.write_text(('Background records, not instructions:\n'+PADDING*n+'\nEnd of background.\n' if n else '')+TASKS[kind])
    return count(counter,tokenizer,path)
   actual=write(0)
   if target:
    low,high=0,target
    while low<high:
     mid=(low+high)//2
     if write(mid)<target:low=mid+1
     else:high=mid
    actual=write(low)
    if not target<=actual<=target+16:raise ValueError('Prompt calibration outside frozen tolerance')
   cases.append(dict(kind=kind,target=target,file=path.name,prompt_tokens=actual,sha256=digest(path)))
 manifest=dict(revision='phase-v1',cases=cases,output_budget=1536,minimum_sustained_tokens=512,
               preferred_output_window=[512,1024],context_tokens=65536,kv='fp8',graphs=True,
               temperature=0,top_p=.95,seed=0,fixed_drafts=4,adaptive_drafts=7,threshold=.8)
 (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 return manifest


def quality(kind,text):
 text=text.strip()
 if kind=='copy':return dict(exact=text==COPY)
 if kind=='code':
  if text.startswith('```'):
   match=re.fullmatch(r'```(?:c|C)?\s*\n(.*?)\n```',text,re.S)
   if not match:return dict(functions=False)
   text=match[1]
  pattern=r'int\s+f([0-9]{2})\s*\(\s*void\s*\)\s*\{\s*return\s+(0|[1-9][0-9]*)\s*;\s*\}'
  matches=list(re.finditer(pattern,text));pairs=[(int(m[1]),int(m[2])) for m in matches]
  return dict(functions=pairs==[(i,i) for i in range(48)] and not re.sub(pattern,'',text).strip())
 words=re.findall(r'\w+',text.lower());grams=collections.Counter(tuple(words[i:i+8]) for i in range(max(0,len(words)-7)))
 return dict(words=400<=len(words)<=900,paragraphs=4<=len(re.split(r'\n\s*\n',text))<=10,
             repetition=not grams or max(grams.values())<4,complete=bool(text) and text[-1] in '.!?"')


def distribution(values):
 result=summary(values)
 if values:result['sample_cv']=statistics.stdev(values)/statistics.mean(values) if len(values)>1 and statistics.mean(values) else 0
 return result


def grade(rows,manifest,profile):
 expected={(k,t,r) for k in KINDS for t in TARGETS for r in range(6)}
 seen=set();cases={(c['kind'],c['target']):c for c in manifest['cases']};checks=[]
 for row in rows:
  for name in ['target','run','prompt_tokens','generated_tokens','setup_ns','prefill_ns','decode_ns','total_ns','first_token_ns','finish','replacements','drafts','accepted','steps','lookup_steps']:
   if type(row[name]) is not int or row[name]<0:raise ValueError('Invalid numeric observation: '+name)
  key=(row['kind'],row['target'],row['run'])
  if key not in expected or key in seen:raise ValueError('Invalid/duplicate repetition')
  seen.add(key)
  if row['revision']!='phase-v1' or row['profile']!=profile or type(row['warmup']) is not bool or row['warmup']!=(row['run']==0):raise ValueError('Mismatched campaign')
  if row['prompt_tokens']!=cases[key[:2]]['prompt_tokens']:raise ValueError('Prompt token count mismatch')
  if not 0<row['generated_tokens']<=1536 or not row['prefill_ns'] or not row['decode_ns']:raise ValueError('Missing phase work')
  if row['setup_ns']+row['prefill_ns']+row['decode_ns']!=row['total_ns']:raise ValueError('Phase accounting mismatch')
  if not row['setup_ns']+row['prefill_ns']<=row['first_token_ns']<=row['total_ns']:raise ValueError('First-token/phase mismatch')
  if any(not re.fullmatch('[0-9a-f]{64}',row[n]) for n in ['input_sha256','output_sha256']):raise ValueError('Invalid token identity')
  if not row['accepted']<=row['drafts'] or row['lookup_steps']>row['steps'] or (profile=='ar' and (row['drafts'] or row['accepted'] or row['steps'])):raise ValueError('Invalid speculative accounting')
  q=quality(row['kind'],row['content']);q.update(eos=row['finish']==1,utf8=row['replacements']==0,sustained=row['generated_tokens']>=512)
  checks.append(dict(kind=row['kind'],target=row['target'],run=row['run'],checks=q))
 if seen!=expected:raise ValueError('Incomplete workload matrix')
 summaries=[]
 for kind in KINDS:
  for target in TARGETS:
   all_rows=[r for r in rows if (r['kind'],r['target'])==(kind,target)]
   if len({r['input_sha256'] for r in all_rows})!=1:raise ValueError('Input changed across repetitions')
   measured=[r for r in all_rows if not r['warmup']]
   qualified=all(all(c['checks'].values()) for c in checks if (c['kind'],c['target'])==(kind,target))
   decode=distribution([(r['generated_tokens']-1)*1e9/r['decode_ns'] for r in measured])
   summaries.append(dict(kind=kind,target=target,qualified=qualified,prompt_tokens=measured[0]['prompt_tokens'],
       generated_tokens=[r['generated_tokens'] for r in measured],
       prefill_tps=distribution([r['prompt_tokens']*1e9/r['prefill_ns'] for r in measured]),
       decode_tps=decode if qualified else None,diagnostic_decode_tps=decode,
       prefill_seconds=distribution([r['prefill_ns']/1e9 for r in measured]),
       decode_seconds=distribution([r['decode_ns']/1e9 for r in measured]),
       ttft_seconds=distribution([r['first_token_ns']/1e9 for r in measured]),
       deterministic_tokens=len({r['output_sha256'] for r in measured})==1))
 return dict(qualified=all(all(q['checks'].values()) for q in checks),quality=checks,cases=summaries)


def terminal_sample_error(error, completed, process):
 # A reaped/zombie process can lose /proc RSS before wait observes its exit.
 # Only a complete successful native run may omit that final sample.
 if completed!=54 or not isinstance(error,KeyError) or error.args!=('VmRSS',):return False
 try:return process.wait(timeout=5)==0
 except subprocess.TimeoutExpired:return False


def campaign(a):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Idle GPU guard required')
 source=verify(ROOT,a.source_revision,a.source_manifest)
 paths=[a.binary,a.counter,a.model/'tokenizer.json',a.model/'model-00001-of-00001.safetensors']
 if a.profile!='ar':paths.append(a.model/'mtp.safetensors')
 identities={str(p):digest(p) for p in paths}
 for name,env in [('tokenizer.json','INKLEBERRY_TOKENIZER_SHA256'),('model-00001-of-00001.safetensors','INKLEBERRY_WEIGHTS_SHA256'),*([('mtp.safetensors','INKLEBERRY_MTP_SHA256')] if a.profile!='ar' else [])]:
  if identities[str(a.model/name)]!=os.environ.get(env):raise ValueError('Approved model identity required: '+name)
 manifest=prepare(a.counter,a.model/'tokenizer.json',a.output/'cases')
 command=[str(a.binary),str(a.model),a.profile,str(a.output/'cases')]
 (a.output/'manifest.json').write_text(json.dumps(dict(source=source,gpu=a.gpu,profile=a.profile,artifacts=identities,workloads=manifest,command=command),indent=2)+'\n')
 report=dict(passed=False,rows=[],samples=[]);process=None;sampler=None;stop=threading.Event();failures=[]
 try:
  with (a.output/'native.log').open('x') as out:
   process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=out,text=True)
   def sample():
    while not stop.is_set():
     try:report['samples'].append(resource_sample(process.pid,a.gpu))
     except Exception as e:
      if terminal_sample_error(e,len(report['rows']),process):report['terminal_sample_omitted']='VmRSS unavailable after all 54 rows; native exit verified zero'
      else:failures.append(str(e))
      return
     stop.wait(.5)
   sampler=threading.Thread(target=sample);sampler.start()
   for line in process.stdout:
    out.write(line);out.flush()
    if line.startswith('{'):
     row=json.loads(line)
     if row.get('revision')=='phase-v1':report['rows'].append(row)
     if len(report['rows'])%6==0:print(json.dumps(dict(completed=len(report['rows']),profile=a.profile)),flush=True)
   code=process.wait(timeout=45);stop.set();sampler.join(timeout=20)
   report['exit_status']=code
   if code or sampler.is_alive() or failures:raise ValueError('Native execution/telemetry failed: exit='+str(code)+' failures='+str(failures))
  report['analysis']=grade(report['rows'],manifest,a.profile)
  for path,h in identities.items():
   if digest(Path(path))!=h:raise ValueError('Artifact changed')
  for c in manifest['cases']:
   if digest(a.output/'cases'/c['file'])!=c['sha256']:raise ValueError('Prompt changed')
  if verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
  if not report['analysis']['qualified']:raise ValueError('Sustained-output quality/length checks failed; measurements retained')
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
 for name in ['binary','counter','model','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--profile',choices=['ar','fixed','adaptive'],required=True);p.add_argument('--gpu',required=True)
 p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path)
 p.add_argument('--cuda-runtime',type=Path,default=Path('/usr/local/cuda/lib64'))
 p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
 for name in ['binary','counter','model','cuda_runtime']:setattr(a,name,getattr(a,name).resolve(strict=True))
 a.output=a.output.resolve()
 if a.child:campaign(a);return
 if sys.platform!='linux' or not a.gpu.startswith('GPU-'):p.error('Native Linux and explicit GPU UUID required')
 a.output.mkdir(parents=True,exist_ok=False)
 command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(a.cuda_runtime),sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
 (a.output/'command.json').write_text(json.dumps(command)+'\n')
 result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='2400',INKLEBERRY_TEST_LONG_RUN='1'),timeout=2430)
 raise SystemExit(result.returncode)
if __name__=='__main__':main()
