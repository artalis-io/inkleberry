#!/usr/bin/env python3
"""Same-device pinned HF reference and FP32 control; retains the CPU verdict."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json,os
from pathlib import Path
from vision_block_reference import load_reference
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['transformers-source','checkpoint','v0','reference','native','output']:p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():p.error('preserve existing CUDA reference evidence')
 if not os.environ.get('INKLEBERRY_TEST_GPU_UUID','').startswith('GPU-'):p.error('guarded reserved GPU required')
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
 torch,np,model,_,_,_,environment,_,_=load_reference(a.transformers_source,a.checkpoint,a.v0,full=True,cpu_only=False)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 torch.use_deterministic_algorithms(True)
 model=model.to('cuda:0');a.output.mkdir()
 policy=json.loads((ROOT/'test/fixtures/vision-encoder-policy.json').read_text());r=json.loads((a.reference/'reference.json').read_text())
 report=dict(format_version=1,scope='same-device HF BF16 parity under existing feature budgets; original CPU gate retained',environment=environment,torch_cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),matmul=dict(tf32=False,bf16_reduced_precision_reduction=False,deterministic=True),results=[],failures=[],passed=False)
 def tensor(raw):return torch.from_numpy(np.frombuffer(raw,dtype='<u2').copy()).view(torch.bfloat16).reshape(-1,2304)
 def compare(x,y):
  x=x.cpu().double();y=y.cpu().double();d=x-y
  rmse=torch.sqrt(torch.sum(d*d,dim=1)/torch.clamp(torch.sum(y*y,dim=1),min=1e-30));cos=torch.sum(x*y,dim=1)/torch.sqrt(torch.clamp(torch.sum(x*x,dim=1)*torch.sum(y*y,dim=1),min=1e-60))
  return dict(worst_row_relative_rmse=float(rmse.max()),minimum_row_cosine=float(cos.min()),relative_rmse=float(torch.sqrt(torch.sum(d*d)/torch.sum(y*y))))
 selected={}
 with torch.inference_mode():
  for case,(w,h,c) in enumerate(policy['cases']):
   name=f'case-{case:02}.canonical.f32';raw=(a.reference/name).read_bytes()
   if hashlib.sha256(raw).hexdigest()!=r['files'].get(name):raise ValueError('tampered CUDA reference input')
   x=torch.from_numpy(np.frombuffer(raw,dtype='<f4').copy()).reshape(-1,40,40,3).to('cuda',dtype=torch.bfloat16);grid=torch.tensor([[1,(h+39)//40,(w+39)//40]],dtype=torch.long)
   output=model(x,grid).pooler_output;torch.cuda.synchronize()
   if not torch.isfinite(output).all():raise ValueError('nonfinite CUDA reference')
   out=output.cpu();raw=out.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes();(a.output/f'case-{case:02}-bf16.bf16').write_bytes(raw)
   name=f'case-{case:02}-stage-27.bf16';native=tensor((a.native/name).read_bytes());cpu_raw=(a.reference/name).read_bytes()
   if hashlib.sha256(cpu_raw).hexdigest()!=r['files'].get(name):raise ValueError('tampered CPU reference')
   cpu=tensor(cpu_raw);m=compare(native,out);entry=dict(case=case,native_vs_cuda_bf16=m,cpu_vs_cuda_bf16=compare(cpu,out),sha256=hashlib.sha256(raw).hexdigest())
   if m['worst_row_relative_rmse']>policy['composed_feature_relative_rmse_max'] or m['minimum_row_cosine']<policy['composed_feature_cosine_min']:report['failures'].append(case)
   report['results'].append(entry)
   if case in [7,12]:selected[case]=(x,grid,native,cpu,out,entry)
   print('CUDA BF16 reference case',case,'native worst row RMSE',m['worst_row_relative_rmse'],flush=True)
  model=model.float()
  for case,(x,grid,native,cpu,bf16_out,entry) in selected.items():
   high=model(x.float(),grid).pooler_output;torch.cuda.synchronize()
   entry['fp32_control']=dict(scope='BF16 input/weights represented exactly; FP32 activations, reference FP32 position/RoPE helpers',native_vs_fp32=compare(native,high),cpu_bf16_vs_fp32=compare(cpu,high),cuda_bf16_vs_fp32=compare(bf16_out,high))
   raw=high.cpu().contiguous().numpy().astype('<f4').tobytes();(a.output/f'case-{case:02}-fp32.f32').write_bytes(raw)
 report['passed']=not report['failures'];(a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
 # This secondary parity check never waives the frozen CPU-equivalence gate.
 if report['failures']:raise SystemExit('Same-device CUDA reference parity gate failed')


if __name__=='__main__':main()
