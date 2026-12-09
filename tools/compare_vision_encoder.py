#!/usr/bin/env python3
"""Complete encoder, local layer and projector qualification (offline CPU oracle)."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json,math,statistics
from pathlib import Path
from compare_vision_block import bf16,metrics
from vision_block_reference import load_reference
from vision_patch_reference import pinned_inventory
from vision_composed import gamma
ROOT=Path(__file__).resolve().parents[1]


def metadata(n,r,policy):
    if n.get('format_version')!=1 or n.get('mode')!='complete-encoder' or n.get('profile')!=policy['profile'] or n.get('tile')!=policy['tile_rows'] or n.get('cleanup') is not True:raise ValueError('incomplete native encoder receipt')
    if r.get('format_version')!=1 or r.get('mode')!='complete-encoder' or r.get('profile')!=policy['profile']:raise ValueError('wrong complete reference mode')
    if len(n.get('weight_sha256',{}))!=422 or n['weight_sha256']!=r.get('weight_sha256'):raise ValueError('encoder weight identities differ')
    cases=n.get('cases')
    if not isinstance(cases,list) or len(cases)!=len(policy['cases']):raise ValueError('incomplete encoder cases')
    for i,(case,(w,h,c)) in enumerate(zip(cases,policy['cases'])):
        tokens=((w+39)//40)*((h+39)//40)
        if case.get('index')!=i or type(case.get('index')) is not int or type(case.get('tokens')) is not int or type(case.get('positions')) is not int or case.get('tokens')!=tokens or case.get('positions')!=tokens*4+1:raise ValueError('encoder case identity/shape mismatch')
        if any(case.get(key) is not True for key in ['canonical_exact','repeat_exact','cancel_recovery','shape_recovery']):raise ValueError('incomplete encoder lifecycle')
        if len(case.get('captures',[]))!=28 or any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s) for s in case['captures']):raise ValueError('incomplete encoder captures')
        times=case.get('elapsed_ns')
        if not isinstance(times,list) or len(times)!=policy['repetitions'] or any(type(t) is not int or t<=0 for t in times):raise ValueError('invalid encoder timing repetitions')


def raw_capture(folder,name,expected,sha,validator=bf16):
    raw=(folder/name).read_bytes()
    if len(raw)!=expected or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('tampered encoder capture: '+name)
    validator(raw)
    return raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['transformers-source','checkpoint','v0','native','reference','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing evidence; output must be new')
    policy=json.loads((ROOT/'test/fixtures/vision-encoder-policy.json').read_text())
    n=json.loads((a.native/'native.json').read_text());r=json.loads((a.reference/'reference.json').read_text());metadata(n,r,policy)
    inventory=pinned_inventory(a.v0/'vision-tensors.json')
    if n['weight_sha256']!={k:v['sha256'] for k,v in inventory.items()}:raise ValueError('native tensor identity differs from V0')
    torch,np,model,rotary,_,_,environment,_,_=load_reference(a.transformers_source,a.checkpoint,a.v0,full=True)
    from transformers.vision_utils import get_vision_position_ids
    def finite(raw):
        values=(np.frombuffer(raw,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
        if not np.isfinite(values).all():raise ValueError('nonfinite encoder capture')
    def capture(folder,name,expected,sha):return raw_capture(folder,name,expected,sha,finite)
    def fast_metrics(a,b):
        x=torch.from_numpy((np.frombuffer(a,dtype='<u2').astype(np.uint32)<<16).view(np.float32)).double()
        y=torch.from_numpy((np.frombuffer(b,dtype='<u2').astype(np.uint32)<<16).view(np.float32)).double()
        xx=torch.sum(x*x);yy=torch.sum(y*y);delta=x-y
        return dict(relative_rmse=float(torch.sqrt(torch.sum(delta*delta)/torch.clamp(yy,min=1e-30))),cosine=float(torch.sum(x*y)/torch.sqrt(torch.clamp(xx*yy,min=1e-60))),max_abs=float(delta.abs().max()))
    # Retain the scalar oracle as a correspondence check; large vectors use
    # the same FP64 reductions without allocating millions of Python objects.
    a_check=(torch.arange(64,dtype=torch.float32)/17).to(torch.bfloat16).view(torch.uint16).numpy().astype('<u2').tobytes()
    b_check=(torch.arange(64,dtype=torch.float32)/19).to(torch.bfloat16).view(torch.uint16).numpy().astype('<u2').tobytes()
    scalar=metrics(bf16(a_check),bf16(b_check));vector=fast_metrics(a_check,b_check)
    if any(abs(scalar[k]-vector[k])>1e-12 for k in scalar):raise ValueError('vector/scalar metric mismatch')
    report=dict(format_version=1,profile=policy['profile'],scope='complete single-image vision encoder; no public provider/HTTP/decoder qualification',policy=policy,environment=environment,results=[],failures=[],passed=False)
    expected_names=set()
    def fail(condition,message):
        if not condition:report['failures'].append(message)
    def tensor(raw,width):return torch.from_numpy(np.frombuffer(raw,dtype='<u2').copy()).view(torch.bfloat16).reshape(-1,width)
    def data(x):
        if not torch.isfinite(x).all():raise ValueError('nonfinite oracle')
        return x.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes()
    def local_budget(actual,reference,label):
        m=fast_metrics(actual,reference)
        fail(m['relative_rmse']<=policy['paired_layer_relative_rmse_max'] and m['cosine']>=policy['paired_layer_cosine_min'],label)
        return m
    with torch.inference_mode():
        for case,((w,h,c),entry) in enumerate(zip(policy['cases'],n['cases'])):
            rows,cols=(h+39)//40,(w+39)//40;tokens=rows*cols;positions=tokens*4+1
            input_name=f'case-{case:02}.pixels'
            if hashlib.sha256((a.reference/input_name).read_bytes()).hexdigest()!=entry['input_sha256'] or entry['input_sha256']!=r['files'].get(input_name):raise ValueError('input image identity differs')
            def native(boundary):
                name=f'case-{case:02}-stage-{boundary:02}.bf16';expected_names.add(name)
                length=positions*2048 if boundary<=23 else tokens*(2304 if boundary==27 else 4096)*2
                return capture(a.native,name,length,entry['captures'][boundary])
            first=native(0);x=tensor(first,1024)
            ids=get_vision_position_ids(torch.tensor([[1,rows*2,cols*2]],dtype=torch.long),2);ids=torch.cat([torch.zeros((1,2),dtype=torch.long),ids+1]);cos,sin=rotary(x,ids)
            cu=torch.tensor([0,positions],dtype=torch.int32);layers=[]
            for layer in range(23):
                actual=native(layer+1);reference=data(model.layers[layer](x,cu_seqlens=cu,position_embeddings=(cos,sin)))
                layers.append(local_budget(actual,reference,f'case {case} layer {layer}'))
                x=tensor(actual,1024)
            merged=native(24)
            fail(merged==actual[2048:],f'case {case} class-skipping merger layout')
            h_raw=native(25);h_actual=tensor(h_raw,4096);act_raw=native(26);activated=tensor(act_raw,4096);out_raw=native(27);out=tensor(out_raw,2304)
            if entry['feature_sha256']!=hashlib.sha256(out_raw).hexdigest():raise ValueError('feature receipt identity mismatch')
            projection=[]
            for src,weight,actual_tensor,label in [(tensor(merged,4096),model.merger.linear_1.weight,h_actual,'in'),(activated,model.merger.linear_2.weight,out,'out')]:
                source=src.double();weights=weight.double();exact=source@weights.T;absolute=source.abs()@weights.abs().T
                bound=(gamma(8194,2**-24)+gamma(8194,2**-53))*absolute+8194*2**-149
                bound+=(exact.abs()+bound)/256+2**-134
                delta=(actual_tensor.double()-exact).abs()
                fail(bool(torch.all(delta<=bound)),f'case {case} projector {label} FP64 bound')
                projection.append(dict(operation=label,max_absolute_error=float(delta.max()),max_bound_ratio=float((delta/torch.clamp(bound,min=1e-300)).max())))
                del source,weights,exact,absolute,bound,delta
            cpu_activation=model.merger.act(h_actual);native_activation=activated.double();ref_activation=cpu_activation.double()
            _,exponent=torch.frexp(torch.maximum(native_activation.abs(),ref_activation.abs()));ulp=torch.exp2(torch.clamp(exponent.double()-1,min=-126)-7)
            fail(bool(torch.all((native_activation-ref_activation).abs()<=policy['activation_ulps']*ulp+policy['activation_absolute_floor'])),f'case {case} exact GELU')
            name=f'case-{case:02}-stage-27.bf16'
            cpu=capture(a.reference,name,len(out_raw),r['files'].get(name))
            composed=fast_metrics(out_raw,cpu);cpu_tensor=tensor(cpu,2304).double();native_tensor=out.double()
            relative=torch.sqrt(torch.sum((native_tensor-cpu_tensor)**2,dim=1)/torch.clamp(torch.sum(cpu_tensor**2,dim=1),min=1e-30))
            cosine=torch.sum(native_tensor*cpu_tensor,dim=1)/torch.sqrt(torch.clamp(torch.sum(native_tensor**2,dim=1)*torch.sum(cpu_tensor**2,dim=1),min=1e-60))
            worst=float(relative.max());lowest=float(cosine.min())
            fail(worst<=policy['composed_feature_relative_rmse_max'] and lowest>=policy['composed_feature_cosine_min'],f'case {case} composed feature rows')
            times=[t/1e6 for t in entry['elapsed_ns']]
            report['results'].append(dict(case=case,tokens=tokens,layers=layers,projector=projection,composed=composed,worst_feature_row_relative_rmse=worst,minimum_feature_row_cosine=lowest,latency_ms=dict(samples=times,median=statistics.median(times),minimum=min(times),maximum=max(times))))
            print('evaluated complete encoder case',case,'worst local RMSE',max(v['relative_rmse'] for v in layers),'worst feature row RMSE',worst,flush=True)
    if {p.name for p in a.native.glob('*.bf16')}!=expected_names:raise ValueError('unexpected/missing encoder snapshots')
    report['passed']=not report['failures'];a.output.write_text(json.dumps(report,indent=2)+'\n')
    if report['failures']:raise SystemExit('Complete encoder numerical gate failed; see report')


if __name__=='__main__':main()
