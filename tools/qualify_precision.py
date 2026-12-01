#!/usr/bin/env python3
"""RTX diagnostic: frozen 8K AR precision controls and aligned first-divergence logits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from benchmark_phases import quality
from compare_phase_reference import ids_hash,code_check,REFERENCE
from compare_boundary_logits import floats,vector_metrics
from model_release import digest
from process_tree import run
from qualification_source import verify
ROOT=Path(__file__).resolve().parents[1]
MATRIX=(('nvfp4','fp8',2,1),('nvfp4','bf16',2,0),('exact','bf16',0,0),('exact','fp8',0,1))


def selected(reference):
 if not reference.get('completed') or not reference.get('template_ids_identical') or reference.get('reference_revision')!=REFERENCE:raise ValueError('Completed audited reference required')
 result=[]
 for which,kind in enumerate(('code','prose')):
  cases=[c for c in reference['cases'] if (c['kind'],c['target'])==(kind,8192)]
  refs=[r for r in reference['runs'] if (r['kind'],r['target'])==(kind,8192)]
  if len(cases)!=1 or len(refs)!=2 or refs[0]['tokens']!=refs[1]['tokens'] or not all(all(r['checks'].values()) for r in refs):raise ValueError('Stable passing reference cases required')
  c=cases[0];r=refs[0]
  if ids_hash(c['ids'])!=c['ids_sha256'] or ids_hash(r['tokens'])!=r['output_sha256']:raise ValueError('Invalid reference token identity')
  result.append(dict(which=which,kind=kind,prompt=c['ids'],reference=r,prompt_sha256=c['ids_sha256']))
 return result


def validate(row,case,mode,kv):
 ids=row['tokens'];ids_hash(ids)
 if any(type(row[k]) is not int for k in ['case','weight_mode','kv_format','runs','prompt_tokens','finish']):raise ValueError('Invalid receipt counter')
 if (row.get('kind')!='precision-result' or row['case']!=case['which'] or row['weight_mode']!=mode or row['kv_format']!=kv or row['graphs'] is not True or row['runs']!=2 or row['capture_preserved_output'] is not True or row['prompt_tokens']!=len(case['prompt']) or row['prompt_sha256']!=case['prompt_sha256'] or row['reference_sha256']!=case['reference']['output_sha256'] or not 1<=len(ids)<=1536):raise ValueError('Invalid precision receipt')
 if row['finish'] not in (0,1) or (row['finish']==1)!=(ids[-1]==200006) or 200006 in ids[:-1]:raise ValueError('Invalid terminal token/finish')
 ref=case['reference']['tokens'];first=next((i for i,(a,b) in enumerate(zip(ids,ref)) if a!=b),None)
 if first is None and len(ids)!=len(ref):first=min(len(ids),len(ref))
 if first is not None and type(row['first_divergence']) is not int:raise ValueError('Invalid divergence counter')
 if row['first_divergence']!=first or (first is not None and first>=len(ids)):raise ValueError('Invalid divergence boundary')
 return first


def boundary(row,case,directory,reference_root):
 index=row['first_divergence']
 if index is None:return None
 logits=floats(directory/f"case-{case['which']}.logits.f32",200058)
 token=row['tokens'][index];ref=case['reference'];expected=ref['tokens'][index]
 if logits[token]!=max(logits):raise ValueError('Replay does not preserve actual argmax')
 top=ref['top10_by_step'][index]
 if top['index']!=index or expected not in top['ids'] or top['logits'][top['ids'].index(expected)]!=max(top['logits']):raise ValueError('Invalid reference boundary')
 native_top=sorted(range(len(logits)),key=lambda i:(-logits[i],i))[:10]
 result=dict(output_index=index,shared_prefix_sha256=ids_hash(case['prompt']+row['tokens'][:index]),native_selected=token,reference_selected=expected,native_top10_ids=native_top,native_top10_logits=[logits[i] for i in native_top],reference_top10_ids=top['ids'],reference_top10_logits=top['logits'],native_margin_over_reference=float(logits[token]-logits[expected]),reference_choice_native_rank=1+sum(v>logits[expected] for v in logits),native_logits_sha256=digest(directory/f"case-{case['which']}.logits.f32"))
 if token in top['ids']:
  result['reference_margin_over_native']=top['logits'][top['ids'].index(expected)]-top['logits'][top['ids'].index(token)]
  result['native_choice_reference_rank_in_top10']=1+sum(v>top['logits'][top['ids'].index(token)] for v in top['logits'])
 else:
  result['reference_margin_over_native_lower_bound']=top['logits'][0]-top['logits'][-1]
  result['native_choice_reference_rank_in_top10']=None
 if index==0:
  path=reference_root/f"first-{case['kind']}-8192-0.f32";hf=floats(path,200058)
  if any(hf[t]!=v for t,v in zip(top['ids'],top['logits'])) or hf[expected]!=max(hf):raise ValueError('Reference full logits do not match trace')
  result['full_reference_logits_sha256']=digest(path);result['full_vector_metrics']=vector_metrics(logits,hf)
 return result


def campaign(a):
 source=verify(ROOT,a.source_revision,a.source_manifest)
 release=json.loads((a.reference_root.parent/'device-release.json').read_text())
 if release.get('gpu_uuid')!=a.gpu or release.get('completed') is not True:raise ValueError('Audited reference GPU identity required')
 path=a.reference_root/'report.json';reference_sha=digest(path);reference=json.loads(path.read_text());cases=selected(reference)
 identities={str(p):digest(p) for p in [a.binary,a.model/'model-00001-of-00001.safetensors',a.model/'tokenizer.json']}
 for name in ['model-00001-of-00001.safetensors','tokenizer.json']:
  if [h for p,h in reference['hashes'].items() if Path(p).name==name]!=[identities[str(a.model/name)]]:raise ValueError('Model identity mismatch')
 input_path=a.output/'input.txt'
 input_path.write_text(''.join(f"{c['which']} {len(c['prompt'])} {len(c['reference']['tokens'])}\n"+' '.join(map(str,c['prompt']))+'\n'+' '.join(map(str,c['reference']['tokens']))+'\n' for c in cases))
 input_sha=digest(input_path)
 report=dict(completed=False,source=source,gpu_uuid=a.gpu,reference_report_sha256=reference_sha,artifacts=identities,input_sha256=input_sha,graphs=True,context_tokens=65536,maximum_new_tokens=1536,rows=[])
 os.environ['CUDA_VISIBLE_DEVICES']=''
 # CPU-only tokenizer from the already installed, independently pinned environment.
 from transformers import PreTrainedTokenizerFast
 tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(a.model/'tokenizer.json'))
 try:
  for weight,kv,mode,format in MATRIX:
   directory=a.output/(weight+'-'+kv);directory.mkdir();log=directory/'run.log'
   command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),'/usr/local/cuda/lib64',str(a.binary),str(a.model),str(input_path),str(directory),weight,kv]
   with log.open('x') as out:
    result=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,INKLEBERRY_TEST_TIMEOUT_SECONDS='1200'),timeout=1230,stdout=out,stderr=subprocess.STDOUT)
   if result.returncode:raise ValueError('Native probe failed: '+weight+'-'+kv+' exit '+str(result.returncode))
   rows=[json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
   if len(rows)!=2 or [r['case'] for r in rows]!=[0,1]:raise ValueError('Incomplete native control')
   for row,case in zip(rows,cases):
    validate(row,case,mode,format)
    if mode==2 and format==1:
     old=[r for r in reference['native']['ar']['rows'] if (r['kind'],r['target'])==(case['kind'],8192)]
     if len(old)!=6 or any(r['output_sha256']!=ids_hash(row['tokens']) for r in old):raise ValueError('Baseline did not reproduce frozen native AR')
    text=tokenizer.decode(row['tokens'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    checks=quality(case['kind'],text);checks.update(eos=row['finish']==1,sustained=len(row['tokens'])>=512,utf8='\ufffd' not in text,no_unexpected_channels=not any(i in (200008,200024,200049) for i in row['tokens']))
    if case['kind']=='code':checks.update(code_check(text,directory/'compile'))
    detail=boundary(row,case,directory,a.reference_root)
    if detail:
     for key in ['native_selected','reference_selected']:detail[key+'_text']=tokenizer.decode([detail[key]],clean_up_tokenization_spaces=False)
    report['rows'].append(dict(weight=weight,kv=kv,case=case['kind'],native=row,text=text,checks=checks,boundary=detail))
    print(json.dumps(dict(weight=weight,kv=kv,case=case['kind'],generated=len(row['tokens']),checks=checks,first_divergence=row['first_divergence'])),flush=True)
  for p,h in identities.items():
   if digest(Path(p))!=h:raise ValueError('Artifact changed')
  if digest(path)!=reference_sha or digest(input_path)!=input_sha or verify(ROOT,a.source_revision,a.source_manifest)!=source:raise ValueError('Source/input changed')
  report['completed']=True
 except BaseException as e:report['failure']=str(e);raise
 finally:(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['binary','reference-root','model','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True);p.add_argument('--source-manifest',type=Path);a=p.parse_args()
 if sys.platform!='linux':p.error('Native Linux required')
 for name in ['binary','reference_root','model']:setattr(a,name,getattr(a,name).resolve(strict=True))
 a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
 campaign(a)
if __name__=='__main__':main()
