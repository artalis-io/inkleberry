#!/usr/bin/env python3
"""Diagnostic reference sensitivity, never a replacement promotion oracle."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json
from pathlib import Path
from vision_block_reference import load_reference
ROOT=Path(__file__).resolve().parents[1]


def bf16_boundaries(torch, model, linear_only):
 """Independent diagnostic arithmetic; original BF16 operands/boundaries retained.
 This changes only this offline tool's loaded model and process, never an oracle.
 """
 import types
 from transformers.models.inkling2 import modeling_inkling2 as hf
 def linear(self, x):
  result = x.double() @ self.diagnostic_weight.T
  if self.diagnostic_bias is not None: result = result + self.diagnostic_bias
  return result.to(x.dtype)
 def norm(self, x):
  return torch.nn.functional.layer_norm(x.double(), self.normalized_shape,
   self.weight.double(), self.bias.double(), self.eps).to(x.dtype)
 class Gelu(torch.nn.Module):
  def forward(self, x):
   return torch.nn.functional.gelu(x.double(), approximate='none').to(x.dtype)
 def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
  if attention_mask is not None or dropout != 0.0 or kwargs.get('sinks') is not None or kwargs.get('position_bias') is not None:
   raise ValueError('unsupported FP64 diagnostic attention')
  scores = (query.double() @ key.transpose(2, 3).double()).to(query.dtype)
  scores = (scores * scaling).to(query.dtype)
  probability = torch.softmax(scores.double(), dim=-1).to(query.dtype)
  output = (probability.double() @ value.double()).to(query.dtype)
  return output.transpose(1, 2).contiguous(), probability
 for module in model.modules():
  if isinstance(module, torch.nn.Linear):
   module.diagnostic_weight = module.weight.double()
   module.diagnostic_bias = module.bias.double() if module.bias is not None else None
   module.forward = types.MethodType(linear, module)
 original_attention = hf.eager_attention_forward
 if not linear_only:
  for module in model.modules():
   if isinstance(module, torch.nn.LayerNorm):module.forward = types.MethodType(norm, module)
  for layer in model.layers:layer.mlp.activation_fn = Gelu()
  model.merger.act = Gelu()
  hf.eager_attention_forward = attention
 # The caller always restores the module function, including exception paths.
 return lambda: setattr(hf, 'eager_attention_forward', original_attention)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['transformers-source','checkpoint','v0','reference','native','output']:p.add_argument('--'+key,type=Path,required=True)
 p.add_argument('--mode',choices=['fp64','bf16-linear','bf16-operators'],default='fp64')
 p.add_argument('--cases',type=int,nargs='+',choices=range(13),default=None)
 a=p.parse_args()
 if a.mode=='fp64' and a.cases is not None:p.error('--cases applies only to explicit BF16-boundary diagnostics')
 if a.cases is not None and len(set(a.cases))!=len(a.cases):p.error('duplicate diagnostic cases')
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
 if a.mode!='fp64':
  report.update(mode=a.mode,scope='diagnostic only; FP64 operator control retains BF16 boundaries; no qualification or replacement goldens',passed=None)
  restore=bf16_boundaries(torch,model,a.mode=='bf16-linear')
  try:
   with torch.inference_mode():
    for case in (a.cases if a.cases is not None else [0,2,7,12]):
     w,h,c=policy['cases'][case];grid=torch.tensor([[1,(h+39)//40,(w+39)//40]],dtype=torch.long)
     x=torch.from_numpy(np.frombuffer(read(case,'canonical.f32'),dtype='<f4').copy()).reshape(-1,40,40,3).to(torch.bfloat16)
     name=f'case-{case:02}-stage-27.bf16';raw=(a.reference/name).read_bytes()
     if hashlib.sha256(raw).hexdigest()!=r['files'].get(name):raise ValueError('tampered CPU boundary')
     result=model(x,grid).pooler_output
     if not torch.isfinite(result).all():raise ValueError('nonfinite BF16-boundary control')
     data=result.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes()
     (a.output/f'case-{case:02}.bf16').write_bytes(data)
     entry=dict(case=case,output_sha256=hashlib.sha256(data).hexdigest(),versus_pinned_cpu_bf16=compare(result,bf(raw)))
     report['results'].append(entry);print('BF16-boundary diagnostic',a.mode,entry,flush=True)
  finally:restore()
  (a.output/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
  return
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
