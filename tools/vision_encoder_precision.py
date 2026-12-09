#!/usr/bin/env python3
"""Diagnostic reference sensitivity, never a replacement promotion oracle."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json
from pathlib import Path
from vision_block_reference import load_reference
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['transformers-source','checkpoint','v0','reference','native','output']:p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():p.error('preserve existing diagnostic output')
 torch,np,model,_,_,_,environment,_,_=load_reference(a.transformers_source,a.checkpoint,a.v0,full=True)
 policy=json.loads((ROOT/'test/fixtures/vision-encoder-policy.json').read_text());r=json.loads((a.reference/'reference.json').read_text());a.output.mkdir()
 def read(case,kind):
  name=f'case-{case:02}.'+kind;raw=(a.reference/name).read_bytes()
  if hashlib.sha256(raw).hexdigest()!=r['files'].get(name):raise ValueError('tampered precision input')
  return raw
 def bf(raw):return torch.from_numpy(np.frombuffer(raw,dtype='<u2').copy()).view(torch.bfloat16).reshape(-1,2304)
 def compare(x,y):
  x=x.double();y=y.double();d=x-y
  rmse=torch.sqrt(torch.sum(d*d,dim=1)/torch.clamp(torch.sum(y*y,dim=1),min=1e-30));cos=torch.sum(x*y,dim=1)/torch.sqrt(torch.clamp(torch.sum(x*x,dim=1)*torch.sum(y*y,dim=1),min=1e-60))
  return dict(worst_row_relative_rmse=float(rmse.max()),minimum_row_cosine=float(cos.min()),relative_rmse=float(torch.sqrt(torch.sum(d*d)/torch.sum(y*y))))
 report=dict(format_version=1,scope='diagnostic only; FP64 activation control removes BF16 intermediate rounding and retains reference FP32 position/RoPE helpers',environment=environment,results=[])
 cases={}
 with torch.inference_mode():
  for case in [7,12]:
   w,h,c=policy['cases'][case];grid=torch.tensor([[1,(h+39)//40,(w+39)//40]],dtype=torch.long)
   x=torch.from_numpy(np.frombuffer(read(case,'canonical.f32'),dtype='<f4').copy()).reshape(-1,40,40,3).to(torch.bfloat16)
   name=f'case-{case:02}-stage-27.bf16';raw=(a.reference/name).read_bytes()
   if hashlib.sha256(raw).hexdigest()!=r['files'][name]:raise ValueError('tampered reference output')
   original=bf(raw);native=bf((a.native/name).read_bytes())
   repeat=model(x,grid).pooler_output
   if not torch.equal(repeat,original):raise ValueError('pinned CPU BF16 reference did not repeat')
   entry=dict(case=case,pinned_cpu_repeat_exact=True)
   saved=torch.backends.mkldnn.enabled
   try:
    torch.backends.mkldnn.enabled=False
    fallback=model(x,grid).pooler_output
    entry['cpu_no_mkldnn_vs_pinned']=compare(fallback,original)
    entry['native_vs_cpu_no_mkldnn']=compare(native,fallback)
   except (RuntimeError,NotImplementedError) as error:entry['cpu_no_mkldnn_skip']=str(error)
   finally:torch.backends.mkldnn.enabled=saved
   cases[case]=(x,grid,original,native,entry)
  model=model.double()
  for case,(x,grid,original,native,entry) in cases.items():
   high=model(x.double(),grid).pooler_output
   if not torch.isfinite(high).all():raise ValueError('nonfinite FP64 control')
   raw=high.contiguous().numpy().astype('<f8').tobytes();path=a.output/f'case-{case:02}-fp64.f64';path.write_bytes(raw)
   entry['fp64_sha256']=hashlib.sha256(raw).hexdigest();entry['native_vs_fp64']=compare(native,high);entry['pinned_cpu_bf16_vs_fp64']=compare(original,high)
   report['results'].append(entry);print('precision diagnostic completed',case,flush=True)
 (a.output/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
