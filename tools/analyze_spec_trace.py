#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Read-only comparison of bounded speculative phase traces; no numerical waiver."""
import argparse
import json
import math
from pathlib import Path
import struct

STAGES=['embedding','attention_input','qrgs','key_projection','value_projection','attention_gated_half',
        'attention_output_projection','router_logits','router_weights','router_ids',
        'moe_output','final_norm','logits']


def load(root,temporal):
    blob=(root/f'temporal-{temporal}.bin').read_bytes()
    result={};offset=0
    for line in (root/f'temporal-{temporal}.jsonl').read_text().splitlines():
        row=json.loads(line);dtype=row['dtype'];width=row['width']
        if dtype not in ('f16','f32','i32') or type(width)is not int or not 1<=width<=200058:
            raise ValueError('bad trace type/width')
        if type(row['position'])is not int or not 1<=row['position']<=32 or type(row['visit'])is not int or not 0<=row['visit']<=48 or row['stage'] not in STAGES:
            raise ValueError('bad trace key')
        size=width*(2 if dtype=='f16' else 4)
        key=(row['position'],row['visit'],row['stage'])
        if row['offset']!=offset or offset+size>len(blob) or key in result:
            raise ValueError('bad offset, truncation or duplicate trace')
        raw=blob[offset:offset+size];offset+=size
        values=struct.unpack('<'+str(width)+{'f16':'e','f32':'f','i32':'i'}[dtype],raw)
        if not all(math.isfinite(x) for x in values):raise ValueError('nonfinite trace')
        result[key]=(dtype,values,raw)
    if not result or offset!=len(blob):raise ValueError('empty/trailing trace')
    return result


def replay(root,ar,spec):
    p=root/'attention-replay.f32'
    if not p.exists():return None
    key=(2,0,'attention_gated_half')
    if key not in ar or key not in spec:raise ValueError('missing isolated attention operands')
    raw=p.read_bytes();width=len(ar[key][1])
    if len(raw)!=width*4:raise ValueError('truncated isolated replay')
    values=struct.unpack('<'+str(width)+'f',raw)
    if not all(math.isfinite(x) for x in values):raise ValueError('nonfinite isolated replay')
    rounded=struct.pack('<'+str(width)+'e',*values)
    caches={}
    for kind in ('k','v'):
        left=sorted(root.glob(f'kv-1-{kind}-*.bin'))
        right=sorted(root.glob(f'kv-2-{kind}-*.bin'))
        if not left or [p.name.split('-',2)[2] for p in left]!=[p.name.split('-',2)[2] for p in right]:
            raise ValueError('missing KV cache counterparts')
        caches[kind]={'bytes':sum(p.stat().st_size for p in left),
                      'parts':len(left),'identical':all(a.read_bytes()==b.read_bytes() for a,b in zip(left,right))}
    return {'causal_row':2,'visit':0,'kv':caches,
            'singleton_replay_matches_ar_half':rounded==ar[key][2],
            'singleton_replay_matches_temporal_half':rounded==spec[key][2]}


def compare(root):
    ar=load(root,1);spec=load(root,2)
    if not spec.keys()<=ar.keys():raise ValueError('missing reference operands')
    differences=[];logits=[]
    order=lambda k:(k[0],k[1],STAGES.index(k[2]))
    for key in sorted(spec,key=order):
        dtype,a,raw_a=ar[key];other,b,raw_b=spec[key]
        if dtype!=other or len(a)!=len(b):raise ValueError('incompatible operands')
        if raw_a!=raw_b:
            diffs=[abs(x-y) for x,y in zip(a,b)]
            differences.append({'position':key[0],'visit':key[1],'stage':key[2],
                'different_elements':sum(x!=y for x,y in zip(a,b)),
                'width':len(a),'max_abs':max(diffs),'rms':math.sqrt(sum(x*x for x in diffs)/len(diffs))})
        if key[2]=='logits':
            top_a=sorted(range(len(a)),key=lambda i:(-a[i],i))[:5]
            top_b=sorted(range(len(b)),key=lambda i:(-b[i],i))[:5]
            logits.append({'position':key[0],'ar_top':[[i,a[i]] for i in top_a],
                'spec_top':[[i,b[i]] for i in top_b],
                'ar_margin':a[top_a[0]]-a[top_a[1]],'spec_margin':b[top_b[0]]-b[top_b[1]],
                'max_abs':max(abs(x-y) for x,y in zip(a,b)),'argmax_equal':top_a[0]==top_b[0]})
    return {'scope':'Read-only same-prefix trace comparison; not a correctness/performance promotion',
            'reference_records':len(ar),'candidate_records':len(spec),'differing_records':len(differences),
            'first_difference':differences[0] if differences else None,
            'first_logit_disagreement':next((r for r in logits if not r['argmax_equal']),None),
            'differences':differences,'logits':logits,'attention_replay':replay(root,ar,spec)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=compare(a.directory)
    with a.out.open('x') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('differences','logits')}))


if __name__=='__main__':main()
