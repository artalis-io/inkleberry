#!/usr/bin/env python3
"""Optional offline HF behavioral reference for frozen phase-v1 prompts (not a speed benchmark)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from benchmark_phases import grade,quality,KINDS,TARGETS
from model_release import digest
from process_tree import run
from qualification_source import verify
ROOT=Path(__file__).resolve().parents[1]
REFERENCE='b62646bbda836d467060b7e3d64028202079b77d'


def ids_hash(ids):
 if not ids or any(type(i) is not int or not 0<=i<200058 for i in ids):raise ValueError('Invalid token IDs')
 return hashlib.sha256(b''.join(struct.pack('<i',i) for i in ids)).hexdigest()


def code_check(text,workspace):
 # Only the independently checked 48 constant-return definitions may execute.
 if not quality('code',text)['functions']:return dict(grammar=False,compiled=False,executed=False)
 source=re.sub(r'^```(?:[cC])?\s*|\s*```$','',text.strip()).strip()
 workspace.mkdir()
 path=workspace/'answer.c';path.write_text(source+'\nint main(void) {\n'+''.join(f'if (f{i:02d}() != {i}) return 1;\n' for i in range(48))+'return 0;\n}\n')
 cc=subprocess.run(['cc','-std=c11','-O0','-Wall','-Wextra','-Werror','-pedantic',str(path),'-o',str(workspace/'answer')],capture_output=True,text=True,timeout=20)
 (workspace/'compiler.log').write_text(cc.stdout+cc.stderr)
 if cc.returncode:return dict(grammar=True,compiled=False,executed=False)
 result=subprocess.run([str(workspace/'answer')],capture_output=True,text=True,timeout=5)
 return dict(grammar=True,compiled=True,executed=result.returncode==0)


def check_source(path):
 revision=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True,timeout=30).strip()
 if revision!=REFERENCE or subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True,timeout=30).strip():raise ValueError('Clean pinned Transformers checkout required')
 return {p:digest(path/p) for p in ['src/transformers/models/inkling2_loop/modeling_inkling2_loop.py','src/transformers/core_model_loading.py','src/transformers/conversion_mapping.py']}


def collect(a):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu or os.environ.get('HF_HUB_OFFLINE')!='1':raise ValueError('Reserved GPU and offline loading required')
 source=verify(ROOT,a.source_revision,a.source_manifest);reference=check_source(a.reference_source)
 manifest=json.loads((a.native_root/'ar/manifest.json').read_text());native={};cases=[]
 paths=[a.model/p for p in ['model-00001-of-00001.safetensors','tokenizer.json','chat_template.jinja','config.json']]+[a.counter]
 hashes={str(p):digest(p) for p in paths}
 for profile in ['ar','fixed','adaptive']:
  d=a.native_root/profile;m=json.loads((d/'manifest.json').read_text());receipt=json.loads((d/'summary.json').read_text())
  if receipt['exit_status'] or m['gpu']!=a.gpu or m['workloads']!=manifest['workloads']:raise ValueError('Invalid native receipt/corpus')
  grade(receipt['rows'],m['workloads'],profile)
  for name in ['model-00001-of-00001.safetensors','tokenizer.json']:
   old=[h for p,h in m['artifacts'].items() if Path(p).name==name]
   if old!=[hashes[str(a.model/name)]]:raise ValueError('Native/reference model mismatch')
  native[profile]=dict(summary_sha256=digest(d/'summary.json'),manifest_sha256=digest(d/'manifest.json'),source_revision=m['source']['source_revision'],artifacts=m['artifacts'],rows=receipt['rows'])
 for case in manifest['workloads']['cases']:
  path=a.native_root/'ar/cases'/case['file']
  if digest(path)!=case['sha256']:raise ValueError('Frozen prompt changed')
  ids=json.loads(subprocess.check_output([str(a.counter),str(a.model/'tokenizer.json'),str(path),'--ids'],text=True,timeout=30));h=ids_hash(ids)
  if len(ids)!=case['prompt_tokens']:raise ValueError('Counter length mismatch')
  for d in native.values():
   if any(row['input_sha256']!=h for row in d['rows'] if (row['kind'],row['target'])==(case['kind'],case['target'])):raise ValueError('Native/reference prompt IDs differ')
  cases.append(dict(**case,ids=ids,ids_sha256=h,text=path.read_text()))
 cases.sort(key=lambda c:({'code':0,'prose':1,'copy':2}[c['kind']],c['target']))
 # Reference-only imports; never required by runtime or normal CPU checks.
 import torch,transformers
 from transformers import Inkling2LoopConfig,Inkling2LoopForConditionalGeneration,PreTrainedTokenizerFast
 if not Path(transformers.__file__).resolve().is_relative_to(a.reference_source):raise ValueError('Wrong Transformers source')
 tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(a.model/'tokenizer.json'))
 template=(a.model/'chat_template.jinja').read_text()
 for case in cases:
  rendered=tokenizer.apply_chat_template([dict(role='user',content=case['text'])],chat_template=template,tokenize=False,reasoning_effort='none')+'<|message_model|><|content_text|>'
  if tokenizer.encode(rendered,add_special_tokens=False)!=case['ids']:raise ValueError('Official template/tokenizer differs from exact native input')
 report=dict(completed=False,gpu_uuid=a.gpu,kind='phase-v1-hf-behavioral-reference',source=source,reference_revision=REFERENCE,reference_source=reference,torch=torch.__version__,transformers=transformers.__version__,representation='Original quantized checkpoint officially expanded to BF16; BF16 KV, eager attention/experts. NOT quantization-matched to native NVFP4/FP8.',hashes=hashes,native=native,cases=cases,runs=[],template_ids_identical=True,maximum_new_tokens=1536,repetitions=2,prefill_chunk=2048)
 (a.output/'manifest.json').write_text(json.dumps({k:v for k,v in report.items() if k not in ('native','runs')},indent=2)+'\n')
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 try:
  config=Inkling2LoopConfig.from_pretrained(a.model,local_files_only=True)
  ignored=getattr(config,'quantization_config',None)
  if ignored is not None:delattr(config,'quantization_config')
  report['ignored_quantizer_envelope']=ignored
  model,loading=Inkling2LoopForConditionalGeneration.from_pretrained(a.model,config=config,dtype=torch.bfloat16,local_files_only=True,trust_remote_code=False,use_kernels=False,attn_implementation='eager',experts_implementation='eager',output_loading_info=True)
  (a.output/'loading.json').write_text(json.dumps(loading,default=str,indent=2)+'\n')
  if any(loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise ValueError('Incomplete reference weight loading')
  model.to('cuda:0');model.eval()
  with torch.inference_mode():
   for case in cases:
    for repetition in range(2):
     cache=None;output=None;at=0;started=time.monotonic();torch.cuda.reset_peak_memory_stats()
     while at<len(case['ids']):
      remaining=len(case['ids'])-at;n=min(2048,(remaining-1)&~7) if remaining>32 else min(8,remaining)
      output=model(input_ids=torch.tensor([case['ids'][at:at+n]],device='cuda:0'),cache=cache,use_cache=True,logits_to_keep=1);cache=output.cache;at+=n
     ids=[];top=[]
     for index in range(1536):
      logits=output.logits[0,-1].float()
      if logits.numel()!=200058 or not torch.isfinite(logits).all():raise ValueError('Invalid reference logits')
      values,indices=logits.topk(10);token=int(torch.argmax(logits));ids.append(token);top.append(dict(index=index,ids=indices.tolist(),logits=values.tolist()))
      if index==0:(a.output/f"first-{case['kind']}-{case['target']}-{repetition}.f32").write_bytes(logits.cpu().contiguous().numpy().tobytes())
      if token==200006:break
      output=model(input_ids=torch.tensor([[token]],device='cuda:0'),cache=cache,use_cache=True,logits_to_keep=1);cache=output.cache
     elapsed=time.monotonic()-started
     text=tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
     checks=quality(case['kind'],text);checks.update(eos=ids[-1]==200006,sustained=len(ids)>=512,utf8='\ufffd' not in text,unexpected_channels=not any(i in (200008,200024,200049) for i in ids))
     if case['kind']=='code':checks.update(code_check(text,a.output/f"compile-{case['target']}-{repetition}"))
     row=dict(kind=case['kind'],target=case['target'],repetition=repetition,input_sha256=case['ids_sha256'],tokens=ids,output_sha256=ids_hash(ids),text=text,raw_text=tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),checks=checks,seconds=elapsed,max_allocated_bytes=torch.cuda.max_memory_allocated(),top10_by_step=top)
     report['runs'].append(row);(a.output/f"{case['kind']}-{case['target']}-{repetition}.json").write_text(json.dumps(row,indent=2)+'\n')
     print(json.dumps({k:row[k] for k in ['kind','target','repetition','checks','seconds','max_allocated_bytes']}),flush=True)
     del cache,output;torch.cuda.empty_cache()
  for p,h in hashes.items():
   if digest(Path(p))!=h:raise ValueError('Input artifact changed')
  if check_source(a.reference_source)!=reference or verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source changed')
  report['repetitions_identical']=all(len({r['output_sha256'] for r in report['runs'] if (r['kind'],r['target'])==(k,t)})==1 for k in KINDS for t in TARGETS)
  report['automatic_quality_passed']=all(all(r['checks'].values()) for r in report['runs'])
  report['completed']=True
 except BaseException as e:report['failure']=str(e);raise
 finally:(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['model','counter','native-root','reference-source','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path);p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
 for n in ['model','counter','native_root','reference_source']:setattr(a,n,getattr(a,n).resolve(strict=True))
 a.output=a.output.resolve()
 if a.child:collect(a);return
 if sys.platform!='linux':p.error('Native Linux required')
 a.output.mkdir(parents=True,exist_ok=False)
 command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),'/usr/local/cuda/lib64',sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
 result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='7200',INKLEBERRY_TEST_LONG_RUN='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1'),timeout=7230)
 raise SystemExit(result.returncode)
if __name__=='__main__':main()
