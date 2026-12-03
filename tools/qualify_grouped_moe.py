#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Exact existing-kernel MoE feasibility gates; no numerical tolerance or speed claims."""
from qualify_batch2 import require, analyze_mma_profile

COUNTS=(1,17,65,1025,2049,4097)


def expert_steps(counts):
    require(isinstance(counts,list) and 2<=len(counts)<=8 and
            all(type(n)is int and n>=1 for n in counts),'invalid expert step counts')
    ordered=sorted(counts)
    return ordered[-1]-ordered[-2],ordered[-2]-1


def validate_dispatch(row,counts,enabled):
    require(row.get('row_policy')==('multiple-active' if enabled else 'per-lane'), 'wrong expert row policy')
    expected=expert_steps(counts) if enabled else (0,0)
    actual=(row.get('single_lane_steps'),row.get('grouped_steps'))
    require(all(type(n)is int for n in actual) and actual==expected,'expert dispatch counts do not match occupancy')


def assess(records,run,baseline,baseline_run,width,*,long_output=False):
    require(type(run.get('exit_code'))is int and run['exit_code']==0,'native process failed or incomplete')
    require(width in (2,4),'only B2/B4 are frozen qualification targets')
    require(run.get('source_unchanged')is True,'source changed during qualification')
    analyze_mma_profile(baseline,baseline_run,**({"long_width":width} if long_output else {"queue_width":width}))
    clean=[];probes=[];dispatches=0;trials=0;probe_total=0;previous=None
    for row in records:
        kind=row.get('kind')
        if kind=='moe_probe':
            require(row.get('pass')is True,'bitwise operator mismatch')
            probes.append((row.get('count'),row.get('visit'),row.get('active_mask')))
            probe_total+=1
        elif kind=='moe_dispatch':
            require(previous=='pair' and row.get('expert_grouped')is True and
                    row.get('physical_width')==width,'missing/wrong grouped expert dispatch')
            validate_dispatch(row,clean[-1]['counts'],True)
            dispatches+=1
        else:
            if kind=='profile_trial':
                require(previous=='moe_dispatch','missing expert dispatch receipt')
                tokens=row.get('tokens',[])
                require(len(tokens)==width,'missing lanes')
                expected=[]
                for count in COUNTS:
                    mask=sum(1<<i for i,t in enumerate(tokens) if len(t)>count)
                    if mask:expected.extend((count,v,mask) for v in range(48))
                require(probes==expected,'missing/duplicate/misowned operator comparisons')
                probes=[];trials+=1
            clean.append(row)
        previous=kind
    require(not probes and dispatches==trials and trials>0,'incomplete expert replay')
    result=analyze_mma_profile(clean,run,**({"long_width":width} if long_output else {"queue_width":width}))
    def captures(rows):
        panels=[];current=None
        for row in rows:
            if row.get('kind')=='workload':current=[];panels.append(current)
            if row.get('kind')=='profile_trial' and row.get('capture')is True:
                current.append(row['tokens'][row['solo_lane']])
        return panels
    require(captures(clean)==captures(baseline),'natural tokens differ from frozen MMA baseline')
    result.update(operator_comparisons=probe_total,frozen_tokens_match=True,
                  scope='Existing-kernel grouped MoE exact operator/occupancy feasibility; not performance or serving promotion')
    return result


def assess_graph(records,run,baseline,baseline_run,width,*,long_output=False):
    require(run.get('source_unchanged')is True, 'source changed during graph qualification')
    clean=[];pending=None;dispatch=False;receipts=0;last_cached=0
    for row in records:
        kind=row.get('kind')
        if kind=='pair':
            require(pending is None, 'incomplete graph pair')
            pending=row;dispatch=False
        elif kind=='moe_dispatch':
            require(pending is not None and not dispatch and row.get('expert_grouped')is True and
                    row.get('physical_width')==width, 'wrong graph expert dispatch')
            validate_dispatch(row,pending['counts'],True);dispatch=True
            continue
        elif kind=='cohort_graph':
            require(pending is not None and dispatch and row.get('enabled')is True and
                    all(type(row.get(k))is int and row[k]>=0 for k in ('captures','launches','cached','prepare_ns')) and
                    row['launches']==max(pending['counts'])-1 and
                    last_cached+row['captures']==row['cached']<=2*width*(1<<width), 'invalid graph cache receipt')
            last_cached=row['cached'];pending=None;receipts+=1
            continue
        elif kind=='profile_trial':
            require(pending is None and dispatch, 'missing graph execution')
            dispatch=False
        clean.append(row)
    require(pending is None and receipts>0, 'missing graph campaign')
    options={'long_width':width} if long_output else {'queue_width':width}
    result=analyze_mma_profile(clean,run,**options)
    analyze_mma_profile(baseline,baseline_run,**options)
    def baseline_tokens(rows):
        return [r['tokens'][r['solo_lane']] for r in rows
                if r.get('kind')=='profile_trial' and r.get('capture')is True]
    require(baseline_tokens(clean)==baseline_tokens(baseline), 'graph natural tokens differ from frozen MMA')
    result.update(frozen_tokens_match=True,graph_receipts=receipts,cached_graphs=last_cached,
                  scope='Exact cohort graph tokens, occupancy/cancellation, legacy replay; not serving promotion',
                  pending=['Public batching ABI and HTTP qualification', 'Full reserved-context retrieval/soak',
                           'Other devices and widths beyond B4'])
    return result
