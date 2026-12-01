#!/usr/bin/env python3
"""One owned diagnostic HTTP worker; frozen new code cohort and external real Pi."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import select
import signal
import subprocess
import sys
import threading
import time
from model_release import digest
from qualification_source import verify
from qualify_context import listening_port
from qualify_http import Client,resource_sample
from qualify_long_tools import server_launch,artifact_identities
from qualify_heldout_http import exchange,receipt,epoll_archive
from qualify_mixed_http import observations
from selective_cases import grade
ROOT=Path(__file__).resolve().parents[1]


def frozen(root):
 manifest=json.loads((root/'manifest.json').read_text())
 from selective_cases import TASKS
 if (manifest.get('version')!=1 or manifest.get('repetitions')!=2 or manifest.get('max_tokens')!=2048 or manifest.get('context_tokens')!=65536 or len(manifest.get('cases',[]))!=12
     or {(c['task'],c['target']) for c in manifest['cases']}!={(k,t) for k in TASKS for t in (0,8192)}):
  raise ValueError('Incomplete frozen cohort')
 identities={str(root/'manifest.json'):digest(root/'manifest.json')}
 for c in manifest['cases']:
  if type(c.get('target')) is not int or type(c.get('prompt_tokens')) is not int or not 1<=c['prompt_tokens']<65000:
   raise ValueError('Invalid frozen input counters')
  for field,hashfield in [('file','sha256'),('harness','harness_sha256'),('reference','reference_sha256')]:
   name=c[field]
   if Path(name).name!=name or digest(root/name)!=c[hashfield]:raise ValueError('Frozen cohort changed')
   identities[str(root/name)]=c[hashfield]
 return manifest,identities


def pi_receipt(value):
 if value.get('executed') is not True or value.get('cancel_policy')!='preserve' or set(value.get('suites',{}))!={'smoke','reliability'}:
  raise ValueError('Incomplete real Pi evidence')
 for suite in value['suites'].values():
  if type(suite.get('exit')) is not int or type(suite.get('passed')) is not bool:
   raise ValueError('Invalid Pi disposition')
  if suite['passed'] and (suite['exit']!=0 or not isinstance(suite.get('report_sha256'),str) or len(suite['report_sha256'])!=64):
   raise ValueError('Pi success without completed evidence')
 value['all_passed']=all(s['passed'] and s['exit']==0 for s in value['suites'].values())
 return value


def provider_environment(env,mode,operands):
 from precision_tradeoff import PINNED
 return dict(env,INKLEBERRY_TEST_PROJECTION_MODE=mode,INKLEBERRY_TEST_PROJECTION_OPERANDS=str(operands),
             INKLEBERRY_TOKENIZER_SHA256=PINNED['tokenizer.json'],
             INKLEBERRY_WEIGHTS_SHA256=PINNED['model-00001-of-00001.safetensors'])


def serve(a):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('Explicit idle GPU guard required')
 source=verify(ROOT,a.source_revision,a.source_manifest)
 cohort,identities=frozen(a.cases)
 identities.update(artifact_identities(a));identities[str(a.operands)]=digest(a.operands)
 from precision_tradeoff import PINNED
 from compare_phase_reference import ids_hash
 for name,checksum in PINNED.items():
  if identities[str(a.model/name)]!=checksum:raise ValueError('Pinned checkpoint identity mismatch')
 expected=json.loads((ROOT/'docs/validation/rtx-quantization-diagnosis-2026-12-01.json').read_text())['inputs']['bf16']['sha256']
 if identities[str(a.operands)]!=expected:raise ValueError('Original BF16 operands required')
 for c in cohort['cases']:
  ids=json.loads(subprocess.check_output([str(a.counter),str(a.model/'tokenizer.json'),str(a.cases/c['file']),'--ids'],text=True,timeout=30))
  if len(ids)!=c['prompt_tokens'] or ids_hash(ids)!=c['input_sha256']:raise ValueError('Frozen tokenizer identity mismatch')
 identities[str(a.keel_archive)]=digest(a.keel_archive);epoll_archive(a.keel_archive)
 code_image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',a.code_image],text=True,timeout=30).strip()
 if code_image!=a.code_image:raise ValueError('Exact existing compiler image digest required')
 report=dict(completed=False,code_quality_passed=False,all_quality_passed=None,mode=a.mode,gpu_uuid=a.gpu,source=source,
  artifacts=identities,code_image=code_image,cohort_sha256=digest(a.cases/'manifest.json'),rows=[],
  scope='Six fresh functions at short/8K context; two repetitions. Real Pi uses existing regression workflows. No isolated performance claim.')
 # Calibrate the frozen scorer with independent trusted C before model execution.
 for task in sorted({c['task'] for c in cohort['cases']}):
  c=next(c for c in cohort['cases'] if c['task']==task)
  if not grade((a.cases/c['reference']).read_text(),(a.cases/c['harness']).read_text(),code_image,a.output/('calibration-'+task))['passed']:
   raise ValueError('Scorer calibration failed: '+task)
 key=secrets.token_hex(32);command,env=server_launch(a,key)
 env=provider_environment(env,a.mode,a.operands)
 identities[str(Path(command[0]))]=digest(Path(command[0]))
 identities[str(a.output/'bundle/lib/libinkleberry_backend.so.1')]=digest(a.output/'bundle/lib/libinkleberry_backend.so.1')
 process=None;drain=None;seen=set();contents={}
 try:
  with (a.output/'server.stderr.log').open('x') as stderr:
   process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=stderr,text=True,env=env)
   if not select.select([process.stdout],[],[],180)[0]:raise ValueError('No native listen event')
   line=process.stdout.readline()
   if not line:raise ValueError('Server exited before readiness; inspect server.stderr.log')
   port=listening_port(line)
   drain=threading.Thread(target=lambda:list(process.stdout),daemon=True);drain.start()
   client=Client(port,key);report['initial_metrics']=client.idle()
   report['initial_resources']=resource_sample(process.pid,a.gpu)
   schedule=[(i,r) for i in range(12) for r in range(2)];random.Random(20261202).shuffle(schedule)
   for index,(which,repetition) in enumerate(schedule):
    c=cohort['cases'][which];stream=bool(repetition)
    request=dict(model='inkling-mini',messages=[dict(role='user',content=(a.cases/c['file']).read_text())],
                 temperature=0,seed=0,top_p=.95,max_tokens=2048,stream=stream,
                 **(dict(stream_options=dict(include_usage=True)) if stream else {}))
    folder=a.output/f'request-{index:02d}';exchange(client,request,folder)
    meta,message,finish,usage,identity=receipt(folder,request)
    if identity in seen or meta['status']!=200:raise ValueError('Response identity/ordinary HTTP failure')
    seen.add(identity)
    if usage['prompt_tokens']!=c['prompt_tokens']:raise ValueError('Counter/HTTP prompt differs')
    text=message.get('content') or ''
    result=grade(text,(a.cases/c['harness']).read_text(),code_image,a.output/f'grade-{index:02d}')
    result.update(eos=finish=='stop',no_tools=not message.get('tool_calls'))
    sha=hashlib.sha256(text.encode()).hexdigest()
    name=c['task'],c['target']
    value=(sha,finish,usage['completion_tokens'])
    if name in contents and contents[name]!=value:raise ValueError('Greedy collected/SSE content or usage differs')
    contents[name]=value
    client.idle()
    report['rows'].append(dict(task=c['task'],target=c['target'],repetition=repetition,stream=stream,
      checks=result,passed=all((result['passed'],result['eos'],result['no_tools'])),
      finish=finish,usage=usage,content_sha256=sha,request_id=meta['headers']['x-request-id'],trace=folder.name))
    (a.output/'progress.json').write_text(json.dumps(dict(phase='code',mode=a.mode,completed=len(report['rows'])))+'\n')
   report['code_metrics']=client.idle();report['code_resources']=resource_sample(process.pid,a.gpu)
   if a.pi_wait_seconds:
    # Controller-local Pi runs through an owned SSH loopback forward. No secret
    # is embedded in the progress record or API command arguments.
    (a.output/'progress.json').write_text(json.dumps(dict(phase='awaiting-pi',mode=a.mode,port=port,
      key_file=str(a.output/'api-key')))+'\n')
    deadline=time.monotonic()+a.pi_wait_seconds;path=a.output/'pi-complete.json'
    while not path.exists():
     if process.poll() is not None:raise ValueError('Server exited while waiting for Pi')
     if time.monotonic()>deadline:raise TimeoutError('External Pi deadline')
     time.sleep(2)
    report['pi']=pi_receipt(json.loads(path.read_text()))
   else:report['pi']=dict(executed=False)
   report['final_metrics']=client.idle();report['final_resources']=resource_sample(process.pid,a.gpu)
   process.send_signal(signal.SIGTERM)
   if process.wait(timeout=45):raise ValueError('Unclean diagnostic provider shutdown')
  records=observations(a.output/'server.stderr.log')
  for row in report['rows']:
   native=records[row['request_id']]
   if (native['outcome']!='completed' or not native['native_called'] or not native['cleanup_complete']
       or native['native_status'] or native['close_status'] or native['output_tokens']!=row['usage']['completion_tokens']):
    raise ValueError('Authoritative lifecycle disagrees with HTTP response')
  hooks=[json.loads(line) for line in (a.output/'server.stderr.log').read_text().splitlines() if line.startswith('{') and json.loads(line).get('kind')=='projection-provider']
  if len(hooks)!=1 or hooks[0]['device_release_ok'] is not True:raise ValueError('Missing clean provider disposition')
  hook=hooks[0];expected={'none':0,'nvfp4-replay':1,'bf16':2}[a.mode]
  if hook['mode']!=expected or (expected and (not hook['prefill_hook_calls'] or not hook['forward_hook_calls'] or hook['source_sha256']!=identities[str(a.operands)])):
   raise ValueError('Intervention did not execute as declared')
  report['hook']=hook
  if any(digest(Path(p))!=h for p,h in identities.items()) or verify(ROOT,a.source_revision,a.source_manifest)!=source:
   raise ValueError('Measurement input changed')
  report['code_quality_passed']=all(row['passed'] for row in report['rows'])
  report['all_quality_passed']=(report['code_quality_passed'] and report['pi']['all_passed']) if a.pi_wait_seconds else None
  report['completed']=True
 except BaseException as error:report['failure']=type(error).__name__+': '+str(error);raise
 finally:
  if process and process.poll() is None:
   process.terminate()
   try:process.wait(timeout=30)
   except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
  if drain:drain.join(timeout=5)
  if process and process.stdout:process.stdout.close()
  report['exit_status']=None if process is None else process.returncode
  (a.output/'api-key').unlink(missing_ok=True)
  (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(completed=report['completed'],code_quality_passed=report['code_quality_passed'],all_quality_passed=report['all_quality_passed'],mode=a.mode,
                       passed=sum(r['passed'] for r in report['rows']),total=len(report['rows']))),flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['server','provider','counter','model','cases','operands','keel-archive','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--mode',choices=('none','nvfp4-replay','bf16'),required=True)
 p.add_argument('--code-image',required=True);p.add_argument('--gpu',required=True)
 p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path)
 p.add_argument('--pi-wait-seconds',type=int,default=0)
 a=p.parse_args();a.profile='ar'
 if sys.platform!='linux' or not 0<=a.pi_wait_seconds<=1800:p.error('Native Linux and bounded Pi wait required')
 for name in ['server','provider','counter','model','cases','operands','keel_archive']:setattr(a,name,getattr(a,name).resolve(strict=True))
 a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
 serve(a)


if __name__=='__main__':main()
