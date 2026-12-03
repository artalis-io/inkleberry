#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Bounded MoE occupancy and overlap-aware Nsight attribution; never a speed gate."""
import json
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import sys
from analyze_batch2_profile import trace, union_ns, family
from qualify_batch2 import require, analyze_mma_profile

STARTS=[16,1024,2048,4096]


def occupancy(records):
    rows=[r for r in records if r.get('kind')=='moe_occupancy']
    require([r.get('step') for r in rows]==[s+i for s in STARTS for i in range(8)], 'missing/repeated routing window')
    windows=[]
    for index,start in enumerate(STARTS):
        histogram=[0]*5;by_visit=[[0]*5 for _ in range(48)]
        expected_mask=15 if index<3 else 2
        for row in rows[index*8:(index+1)*8]:
            require(row.get('active_mask')==expected_mask,'unexpected active cohort')
            visits=row.get('visits');require(isinstance(visits,list) and len(visits)==48,'missing visits')
            for v,h in enumerate(visits):
                require(isinstance(h,list) and len(h)==5 and all(type(n)is int and n>=0 for n in h) and
                        sum(h)==128 and sum(i*n for i,n in enumerate(h))==expected_mask.bit_count()*8,
                        'invalid expert occupancy accounting')
                for i,n in enumerate(h):histogram[i]+=n;by_visit[v][i]+=n
        selections=sum(i*n for i,n in enumerate(histogram));distinct=sum(histogram[1:])
        windows.append({'start_step':start,'steps':8,'active_mask':expected_mask,'visits':384,
                        'expert_occupancy_histogram':histogram,'per_visit_histograms':by_visit,
                        'selections':selections,'distinct_expert_visits':distinct,
                        'redundant_selections':selections-distinct,
                        'selection_redundancy_percent':100*(selections-distinct)/selections,
                        'selected_expert_occupancy_percent':{str(i):100*histogram[i]/distinct for i in range(1,5)}})
    return windows


def capture(path):
    result=trace(path)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName').fetchall()
        copies=db.execute('select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
        kinds=dict(db.execute('select id,label from ENUM_CUDA_MEMCPY_OPER').fetchall())
        api=db.execute('select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId').fetchall()
        shapes=db.execute('select s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName group by s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ').fetchall()
    moe=[(a,b) for a,b,n in rows if family(n) in ('MoE up','MoE down')]
    other=[(a,b) for a,b,n in rows if family(n) not in ('MoE up','MoE down')]
    window=result['kernel_window_ns'];moe_union=union_ns(moe)
    router=[(a,b) for a,b,n in rows if 'ifn_cuda_route_logits_' in n or
            'ifn_cuda_route_select_and_group_' in n]
    result.update(moe_projection_union_ns=moe_union,moe_projection_union_wall_percent=100*moe_union/window,
                  moe_projection_exclusive_ns=result['kernel_union_ns']-union_ns(other),
                  moe_projection_sum_ns=sum(b-a for a,b in moe),
                  moe_projection_kernels=len(moe),router_union_ns=union_ns(router),
                  router_sum_ns=sum(b-a for a,b in router),router_kernels=len(router))
    by_kind={}
    for a,b,size,kind in copies:
        row=by_kind.setdefault(kinds.get(kind,str(kind)),{'calls':0,'bytes':0,'sum_ns':0})
        row['calls']+=1;row['bytes']+=size;row['sum_ns']+=b-a
    result['expert_launch_shapes']=[{'family':family(n),'name':n,'grid':[x,y,z],'block':[bx,by,bz],'calls':count} for n,x,y,z,bx,by,bz,count in shapes if family(n) in ('MoE up','MoE down')]
    result['copies_by_kind']=by_kind
    api_groups={}
    for a,b,n in api:
        group='launch' if 'LaunchKernel' in n else 'copy' if 'Memcpy' in n else 'synchronization' if 'Synchronize' in n else 'other'
        api_groups.setdefault(group,[]).append((a,b))
    result['cpu_api_groups']={k:{'calls':len(v),'sum_ns':sum(b-a for a,b in v),'union_ns':union_ns(v)} for k,v in api_groups.items()}
    result['candidate_expert_packing_scatter_ns']=None
    result['cost_scope']='Projection union overlaps other kernels under PDL; CPU API/copy sums are not additive wall time. Grouped-expert packing/scatter is not implemented.'
    return result


def validate_native(records,report):
    require(report.get('exit_code')==0 and type(report.get('exit_code'))is int and
            report.get('frozen_outputs_match') is True and report.get('source_unchanged') is True,
            'failed/stale/changed observer outputs')
    workloads=[r for r in records if r.get('kind')=='workload']
    require(len(workloads)==1 and workloads[0].get('cases')==[0,1,2,3] and
            workloads[0].get('physical_width')==4,'wrong observer corpus')
    trials=[r for r in records if r.get('kind')=='profile_trial']
    pairs=[r for r in records if r.get('kind')=='pair']
    times=[r for r in records if r.get('kind')=='task_timing']
    require(len(trials)==len(pairs)==len(times)==5 and all(r.get('pass')is True for r in pairs),'incomplete observer replay')
    baseline=[]
    for i,r in enumerate(trials):
        require(r.get('pass')is True and r.get('profile')=='grouped-mma-width4-v1-experimental' and
                r.get('physical_width')==4 and r.get('group_level')==3 and
                r.get('capture')is (i<4) and r.get('solo_lane')==(i if i<4 else -1) and
                r.get('cancel_lane')==-1 and r.get('reverse')==0 and r.get('repetition')==0,'wrong observer schedule')
        tokens=r.get('tokens');require(isinstance(tokens,list) and len(tokens)==4,'missing token rows')
        for lane,t in enumerate(tokens):
            require(isinstance(t,list) and all(type(x)is int and 0<=x<200058 for x in t),'invalid tokens')
            if i<4 and lane!=i:require(len(t)==1,'non-padded solo')
            else:require(2048<=len(t)<8192 and t[-1]==200006,'short/truncated observer')
        if i<4:baseline.append(tokens[i])
        else:require(tokens==baseline,'observer changed occupancy behavior')
        require(pairs[i].get('counts')==list(map(len,tokens)) and pairs[i].get('group_level')==3 and
                pairs[i].get('variant')==1 and pairs[i].get('grouped_head')==1,'wrong observer dispatch')
        require(times[i].get('solo_lane')==r['solo_lane'] and times[i].get('repetition')==0 and
                len(times[i].get('times',[]))==4,'missing observer timing')
        for timeline,t in zip(times[i]['times'],tokens):
            require(len(timeline)==len(t) and all(type(x)is int and x>0 for x in timeline) and
                    all(a<b for a,b in zip(timeline,timeline[1:])),'incomplete observer timeline')
    return {'passed':True,'solo_baselines':4,'collocated_replays':1,'legacy_replays':4,'frozen_outputs_match':True}




def validate_counts(result, mask, grouped=False):
    expected=(1 if grouped else mask.bit_count())*48*8*2
    require(result['moe_projection_kernels']==expected and result['router_kernels']==expected,
            'incomplete or mismatched projection/router capture')



def validate_shapes(result,mask,grouped=False):
    ups=[s for s in result.get('expert_launch_shapes',[]) if s['family']=='MoE up']
    expected_rows=4 if grouped and mask.bit_count()>1 else 1
    expected_calls=(1 if grouped else mask.bit_count())*48*8
    require(ups and sum(s['calls'] for s in ups)==expected_calls and
            all(s['grid'][1:]==[8*expected_rows,1] for s in ups),
            'expert launch rows do not match sequence occupancy policy')


def frozen_tokens(records, baseline):
    def captures(rows):
        return [r['tokens'][r['solo_lane']] for r in rows
                if r.get('kind')=='profile_trial' and r.get('capture')is True]
    actual,expected=captures(records),captures(baseline)
    require(len(actual)==len(expected)==4 and actual==expected, 'observer differs from frozen token baseline')
    return True


def main():
    if len(sys.argv)!=3:raise SystemExit('usage: analyze_moe_profile.py EVIDENCE_DIRECTORY FROZEN_B4_RUN_JSONL')
    root=Path(sys.argv[1]);reports={};records={}
    baseline_path=Path(sys.argv[2])
    baseline=[json.loads(s) for s in baseline_path.read_text().splitlines() if s.startswith('{')]
    analyze_mma_profile(baseline,{'exit_code':0},long_width=4)
    for mode in ('timing','routing'):
        reports[mode]=json.loads((root/mode/'run-report.json').read_text())
        records[mode]=[json.loads(s) for s in (root/mode/'run.jsonl').read_text().splitlines() if s.startswith('{')]
        validate_native(records[mode],reports[mode])
        frozen_tokens(records[mode],baseline)
    require(reports['timing'].get('monitor_valid')is True,'unqualified timing monitor')
    grouped=json.loads((root/'timing'/'manifest.json').read_text()).get('grouped_experts',False)
    if grouped:
        from qualify_grouped_moe import validate_dispatch
        dispatches=[r for r in records['timing'] if r.get('kind')=='moe_dispatch']
        pairs=[r for r in records['timing'] if r.get('kind')=='pair']
        require(len(dispatches)==len(pairs)==5,'missing grouped expert dispatch')
        for dispatch,pair in zip(dispatches,pairs):
            require(dispatch.get('expert_grouped')is True and dispatch.get('physical_width')==4,'wrong grouped observer')
            validate_dispatch(dispatch,pair['counts'],True)
    windows=occupancy(records['routing'])
    captures=[r for r in records['timing'] if r.get('kind')=='moe_capture']
    require(captures==[dict(kind='moe_capture',start_step=s,steps=8,active_mask=15 if i<3 else 2) for i,s in enumerate(STARTS)],'incomplete timing windows')
    for i,w in enumerate(windows):
        w['timing']=capture(root/'timing'/f'capture.{i+1}.sqlite')
        validate_counts(w['timing'],w['active_mask'],grouped)
        validate_shapes(w['timing'],w['active_mask'],grouped)
    print(json.dumps({'passed':True,'promotion_ready':False,'windows':windows,
                      'frozen_token_sequences_match':True,'grouped_experts':grouped,
                      'routing_source':'Frozen baseline diagnostic; grouped route IDs qualified separately' if grouped else 'Independent routing observer',
                      'frozen_baseline_raw_sha256':hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                      'scope':'One bounded instrumented capture per window, frozen synthetic long-output corpus. Not a throughput or grouped-expert promotion.'},indent=2))


if __name__=='__main__':main()
