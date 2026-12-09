#!/usr/bin/env python3
"""Layer-zero numerical/lifecycle qualification; standard library only.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from compare_vision_patch import bf16
from vision_composed import norm_bounds, round_bf16, f32, gamma
from vision_block_reference import STAGES
from vision_patch_reference import CASES
ROOT=Path(__file__).resolve().parents[1]


def verified(folder,receipt,name,bytes_count):
    raw=(folder/name).read_bytes()
    if len(raw)!=bytes_count or hashlib.sha256(raw).hexdigest()!=receipt['files'].get(name):raise ValueError('missing/tampered block oracle: '+name)
    return raw


def metrics(x,y):
    if len(x)!=len(y) or not x:raise ValueError('wrong block vector length')
    xx=math.fsum(t*t for t in x);yy=math.fsum(t*t for t in y)
    difference=math.fsum((a-b)**2 for a,b in zip(x,y))
    return dict(relative_rmse=math.sqrt(difference/max(yy,1e-30)),cosine=math.fsum(a*b for a,b in zip(x,y))/math.sqrt(max(xx*yy,1e-60)),max_abs=max(abs(a-b) for a,b in zip(x,y)))


def compare(native,reference):
    n=json.loads((native/'native.json').read_text());r=json.loads((reference/'reference.json').read_text())
    policy=json.loads((ROOT/'test/fixtures/vision-block-policy.json').read_text())
    if n.get('format_version')!=1 or n.get('cases')!=8 or n.get('snapshots')!=120 or any(n.get(key) is not True for key in ['repeat_exact','cancel_recovery','cleanup','attention_closed_form','gelu_closed_form','native_parent_handoff']):raise ValueError('incomplete native block receipt')
    if r.get('format_version')!=1 or r.get('mode')!='matched-operator-inputs' or r.get('layer')!=0 or r.get('profile')!='inkling2-vision-bf16-v1':raise ValueError('explicit pinned paired block reference required')
    if n.get('weight_sha256')!=r.get('weight_sha256') or len(n['weight_sha256'])!=18:raise ValueError('block weight identity mismatch')
    native_freq_raw=(native/'frequencies.f32').read_bytes();ref_freq_raw=verified(reference,r,'frequencies.f32',64)
    if len(native_freq_raw)!=64:raise ValueError('wrong native frequency table')
    nf=struct.unpack('<16f',native_freq_raw);rf=struct.unpack('<16f',ref_freq_raw)
    for i,(a,b) in enumerate(zip(nf,rf)):
        ideal=10000.0**(-i/16)
        if any(not math.isfinite(value) or abs(value-ideal)>gamma(3,2**-24)*abs(ideal) for value in [a,b]):
            raise ValueError('axial frequency mismatch')
    weights={}
    for name,index in [('norm1-weight',0),('norm1-bias',1),('norm2-weight',2),('norm2-bias',3),('scale1',4),('scale2',5)]:
        raw=verified(reference,r,name+'.bf16',2048)
        if hashlib.sha256(raw).hexdigest()!=n['weight_sha256'][index]:raise ValueError('norm/scale identity mismatch')
        weights[name]=bf16(raw)
    records=[];expected=set();projection_inputs={'q':1024,'k':1024,'v':1024,'projected':1024,'up':1024,'down':4096}
    for w,h,c in CASES:
        tag=f'{w}x{h}-c{c}';positions=((w+39)//40)*((h+39)//40)*4+1;values={}
        for stage in STAGES:
            width=4096 if stage in ['up','activated'] else 1024;name=f'{tag}.{stage}.bf16';expected.add(name)
            raw=(native/name).read_bytes()
            if len(raw)!=positions*width*2:raise ValueError('wrong native block shape')
            if hashlib.sha256(raw).hexdigest()!=r['operands'].get(name):raise ValueError('paired block input identity mismatch')
            x=bf16(raw);y=bf16(verified(reference,r,name,len(raw)));m=metrics(x,y)
            if m['relative_rmse']>policy['relative_rmse_max'] or m['cosine']<policy['cosine_min']:raise ValueError('block operator aggregate budget exceeded: '+name)
            if stage=='input' and raw!=(reference/name).read_bytes():raise ValueError('block input changed')
            if stage in ['q_rotated','k_rotated']:
                before=values['q' if stage=='q_rotated' else 'k']
                if x[:1024]!=before[:1024]:raise ValueError('class token RoPE must be identity')
            if stage in ['q_rotated','k_rotated','activated']:
                for a,b in zip(x,y):
                    ulp=2**(max(math.frexp(max(abs(a),abs(b)))[1]-1,-126)-7)
                    if abs(a-b)>policy['rope_gelu_ulps']*ulp+policy['rope_gelu_absolute_floor']:raise ValueError('block element budget exceeded: '+name)
            if stage in projection_inputs:
                arrays=[]
                for kind in ['dot','abs']:
                    data=verified(reference,r,f'{tag}.{stage}.{kind}.f64',len(x)*8)
                    row=[z[0] for z in struct.iter_unpack('<d',data)]
                    if not all(math.isfinite(z) for z in row):raise ValueError('nonfinite linear oracle')
                    arrays.append(row)
                k=projection_inputs[stage];steps=2*k+2
                for actual,exact,absolute in zip(x,*arrays):
                    bound=(gamma(steps,2**-24)+gamma(steps,2**-53))*absolute+(steps*2**-149)
                    bound+=((abs(exact)+bound)/256)+2**-134
                    if abs(actual-exact)>bound:raise ValueError('biased projection arithmetic bound exceeded: '+name)
            if stage in ['norm1','norm2']:
                inp=values['input' if stage=='norm1' else 'residual']
                for row in range(positions):
                    start=row*1024;limits=norm_bounds(inp[start:start+1024],weights[stage+'-weight'],weights[stage+'-bias'])
                    if any(not low<=v<=high for v,(low,high) in zip(x[start:start+1024],limits)):raise ValueError('block normalization bound exceeded: '+name)
            if stage in ['residual','output']:
                first,second,scale=('input','projected','scale1') if stage=='residual' else ('residual','down','scale2')
                predicted=[round_bf16(f32(a+round_bf16(f32(b*weights[scale][i%1024])))) for i,(a,b) in enumerate(zip(values[first],values[second]))]
                predicted_raw=b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',v))[0]>>16) for v in predicted)
                if raw!=predicted_raw:raise ValueError('block BF16 residual boundary mismatch: '+name)
            if stage=='context':
                high=bf16(verified(reference,r,f'{tag}.attention-f64.bf16',len(raw)));hm=metrics(x,high)
                if hm['relative_rmse']>policy['relative_rmse_max'] or hm['cosine']<policy['cosine_min']:raise ValueError('independent attention oracle mismatch: '+name)
                m['fp64_attention']=hm
            values[stage]=x;records.append(dict(file=name,**m))
    if {p.name for p in native.glob('*.bf16')}!=expected:raise ValueError('missing/extra block captures')
    return dict(passed=True,scope='first-block paired operators only',full_encoder_qualified=False,profile='inkling2-vision-bf16-v1',snapshots=120,policy=policy,results=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['native','reference','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();result=compare(a.native,a.reference)
    with a.output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print('Layer-zero qualification: 120 paired captures passed')


if __name__=='__main__':main()
