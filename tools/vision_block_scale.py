#!/usr/bin/env python3
"""Pinned CPU and scalar qualification for synthetic large block geometries."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
from compare_vision_block import bf16,metrics
from vision_block_reference import load_reference
ROOT=Path(__file__).resolve().parents[1]


def checked_native(folder,policy):
    n=json.loads((folder/'native.json').read_text())
    if n.get('format_version')!=1 or n.get('input_kind')!='synthetic-block-activations-v1':raise ValueError('wrong scale receipt')
    rows,cols=n.get('rows'),n.get('cols')
    if [rows,cols] not in policy['cases'] or any(type(v) is not int for v in [rows,cols]):raise ValueError('unknown scale geometry')
    if n.get('positions')!=rows*cols*4+1 or n.get('tile')!=policy['tile_rows'] or n.get('repetitions')!=policy['repetitions']:raise ValueError('wrong scale configuration')
    if any(n.get(key) is not True for key in ['repeat_exact','recovery_exact','cleanup','cancelled']):raise ValueError('incomplete scale lifecycle')
    times=n.get('elapsed_ns')
    if not isinstance(times,list) or len(times)!=policy['repetitions'] or any(type(t) is not int or t<=0 for t in times):raise ValueError('invalid timing repetitions')
    if n.get('cancel_phase')!='attention' or n.get('cancel_deadline_ns')!=policy['cancel_deadline_ns'] or any(type(n.get(k)) is not int or n[k]<0 for k in ['cancel_elapsed_ns','cancel_overrun_ns','max_poll_gap_ns']):raise ValueError('invalid cancellation measurement')
    if n['cancel_elapsed_ns']-policy['cancel_deadline_ns']!=n['cancel_overrun_ns']:raise ValueError('inconsistent cancellation timing')
    payload={}
    for key in ['input','output']:
        raw=(folder/(key+'.bf16')).read_bytes()
        if len(raw)!=n['positions']*2048 or hashlib.sha256(raw).hexdigest()!=n.get(key+'_sha256'):raise ValueError('tampered scale '+key)
        bf16(raw) # Finite values only, including before tensor import.
        payload[key]=raw
    expected=bytearray(len(payload['input']))
    for i in range(len(expected)//2):
        v=(i*1664525+1013904223)&0xffffffff
        struct.pack_into('<H',expected,i*2,((v>>16)&0x807f)|0x3f00)
    if payload['input']!=expected:raise ValueError('synthetic activation identity mismatch')
    return n,payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['transformers-source','checkpoint','v0','native','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing evidence; output must be new')
    policy=json.loads((ROOT/'test/fixtures/vision-block-scale.json').read_text())
    torch,np,layer,rotary,_,_,environment,hashes,_=load_reference(a.transformers_source,a.checkpoint,a.v0)
    from transformers.vision_utils import get_vision_position_ids
    report=dict(format_version=1,scope=policy['scope'],policy=policy,environment=environment,weight_sha256=hashes,results=[],passed=False)
    with torch.inference_mode():
        for rows,cols in policy['cases']:
            folder=a.native/f'{rows}x{cols}'
            n,payload=checked_native(folder,policy)
            x=torch.from_numpy(np.frombuffer(payload['input'],dtype='<u2').copy()).view(torch.bfloat16).reshape(n['positions'],1024)
            ids=get_vision_position_ids(torch.tensor([[1,rows*2,cols*2]],dtype=torch.long),2)
            ids=torch.cat([torch.zeros((1,2),dtype=torch.long),ids+1]);cos,sin=rotary(x,ids)
            reference=layer(x,cu_seqlens=torch.tensor([0,n['positions']],dtype=torch.int32),position_embeddings=(cos,sin))
            if not torch.isfinite(reference).all():raise ValueError('nonfinite scale reference')
            raw=reference.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes()
            m=metrics(bf16(payload['output']),bf16(raw))
            if m['relative_rmse']>policy['relative_rmse_max'] or m['cosine']<policy['cosine_min']:raise ValueError('large composed block budget exceeded: '+folder.name)
            times=[t/1e6 for t in n['elapsed_ns']]
            entry=dict(rows=rows,cols=cols,positions=n['positions'],native_receipt_sha256=hashlib.sha256((folder/'native.json').read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(raw).hexdigest(),metrics=m,latency_ms=dict(samples=times,median=statistics.median(times),minimum=min(times),maximum=max(times)),cancel_overrun_ms=n['cancel_overrun_ns']/1e6,max_poll_gap_ms=n['max_poll_gap_ns']/1e6)
            report['results'].append(entry)
            print('qualified synthetic block',folder.name,'median ms',entry['latency_ms']['median'],flush=True)
            del x,reference,payload,raw
    report['passed']=True
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
