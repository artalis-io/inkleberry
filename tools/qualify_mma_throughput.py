#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Validate matched teacher-forced C/MMA/C receipts. Not generated-task qualification."""
import math
import random
import statistics as st
from qualify_batch2 import require, distribution


def bootstrap(values):
    rng=random.Random(31012026)
    medians=sorted(st.median(rng.choices(values,k=len(values))) for _ in range(10000))
    return [medians[249],medians[9749]]


def analyze(records, run, *, queue_width=None, moe=False, graphs=False):
    require(type(run.get('exit_code')) is int and run['exit_code']==0, 'failed/incomplete process')
    require(run.get('monitor_valid') is True, 'invalid/contended monitoring')
    require(not (moe or graphs) or queue_width in (2,4), 'MoE timing requires an explicit frozen width')
    width=queue_width or 2
    require(width in (2,4,8), 'unsupported cohort width')
    queue=[0,1,2,3,4,5,6,0]
    cases=[queue[i:i+width] for i in range(0,8,width)] if queue_width else [[0,2],[3,5],[4,6]]
    panels=[];pending=None;last_end=0
    for r in records:
        kind=r.get('kind')
        if kind=='workload':
            require(pending is None and len(panels)<len(cases) and r.get('pair')==len(panels) and
                    r.get('cases')==cases[len(panels)],'wrong workload')
            require(not queue_width or r.get('physical_width')==width, 'wrong physical width')
            panels.append({'workload':r,'pairs':[],'forced':None})
        elif kind=='forced_tokens':
            require(bool(panels) and panels[-1]['forced'] is None,'unexpected forced sequence')
            targets=r.get('tokens')
            require(isinstance(targets,list) and len(targets)==width and all(isinstance(t,list) and
                    2<=len(t)<=96 and all(type(x)is int and 0<=x<200058 for x in t) for t in targets),'invalid forced targets')
            panels[-1]['forced']=targets
        elif kind=='pair':
            require(bool(panels) and panels[-1]['forced'] is not None and pending is None and r.get('pass') is True,'bad pair')
            require(all(type(r.get(k)) is int for k in ['variant','repetition','reverse','cancel_lane',
                    'group_level','grouped_head','decode_tokens','decode_ns']), 'invalid integer metadata')
            pending=r
        elif kind=='moe_dispatch' and (moe or graphs):
            require(pending is not None and '_expert_grouped' not in pending and
                    type(r.get('expert_grouped'))is bool and r['expert_grouped']==(graphs or bool(pending['variant'])) and
                    r.get('physical_width')==width,'wrong expert dispatch')
            from qualify_grouped_moe import validate_dispatch
            validate_dispatch(r,pending['counts'],graphs or bool(pending['variant']))
            pending['_expert_grouped']=r['expert_grouped']
        elif kind=='cohort_graph' and graphs:
            require(pending is not None and '_graph' not in pending and
                    r.get('enabled') is bool(pending['variant']) and
                    all(type(r.get(k))is int and r[k]>=0 for k in ('captures','launches','cached','prepare_ns')) and
                    r['cached']<=2*width*(1<<width), 'invalid graph receipt')
            steps=max(pending['counts'])-1
            require(r['launches']==(steps if pending['variant'] else 0) and
                    (pending['variant'] or r['captures']==0), 'missing graph execution')
            pending['_graph']=r
        elif kind=='teacher_forced':
            require(pending is not None,'missing pair')
            for key in ['variant','repetition','reverse']:
                require(r.get(key)==pending.get(key),'mixed receipts')
            require(type(r.get('start_ns'))is int and type(r.get('end_ns'))is int and
                    r['end_ns']-r['start_ns']==pending['decode_ns'] and
                    r['start_ns']>=last_end and r['end_ns']>r['start_ns'],'bad timing boundaries')
            last_end=r['end_ns']
            disagreements=r.get('disagreements')
            require(isinstance(disagreements,list) and len(disagreements)==width and
                    all(type(x)is int and x>=0 for x in disagreements),'bad disagreement counts')
            require(moe or graphs or r['variant']==1 or disagreements==[0]*width,'B1 control differs from legacy targets')
            panels[-1]['pairs'].append((pending,r));pending=None
        elif kind=='queue_predictions' and queue_width:
            require(panels and panels[-1]['pairs'] and 'predictions' not in panels[-1]['pairs'][-1][1], 'unpaired predictions')
            previous,timing=panels[-1]['pairs'][-1]
            predictions=r.get('tokens')
            require(isinstance(predictions,list) and len(predictions)==width and all(isinstance(t,list) and
                    len(t)==n and all(type(x)is int and 0<=x<200058 for x in t)
                    for t,n in zip(predictions,previous['counts'])), 'invalid predicted tokens')
            require(moe or graphs or previous['variant']==1 or predictions==panels[-1]['forced'], 'control predictions changed')
            require([sum(a!=b for a,b in zip(row,target)) for row,target in zip(predictions,panels[-1]['forced'])]==timing['disagreements'], 'prediction/disagreement mismatch')
            timing['predictions']=predictions
        elif kind=='task_timing' and queue_width:
            require(panels and panels[-1]['pairs'] and 'times' not in panels[-1]['pairs'][-1][1], 'unpaired timeline')
            previous,timing=panels[-1]['pairs'][-1]
            times=r.get('times')
            require(r.get('solo_lane')==-1 and r.get('repetition')==previous['repetition'] and
                    isinstance(times,list) and len(times)==width and all(isinstance(t,list) and len(t)==n and
                    all(type(x)is int and x>0 for x in t) and all(a<b for a,b in zip(t,t[1:])) and
                    t[0]<=timing['start_ns'] and all(timing['start_ns']<=x<=timing['end_ns'] for x in t[1:])
                    for t,n in zip(times,previous['counts'])), 'invalid per-request timeline')
            timing['times']=times
        else:
            raise ValueError('unexpected throughput record')
    require(len(panels)==len(cases) and pending is None,'incomplete panels')
    summaries=[]
    for p in panels:
        pairs=p['pairs']; require(len(pairs)==33,'incomplete bracketed blocks')
        counts=list(map(len,p['forced'])); gains=[];rates=[];controls=[];times=[]
        disagreements=0
        for rep in range(11):
            block=pairs[rep*3:rep*3+3]
            require([r['variant'] for r,t in block]==[0,1,0],'bad control order')
            for r,t in block:
                require(r['repetition']==rep and r['reverse']==rep%2 and r['cancel_lane']==-1 and
                        r['counts']==counts and r['decode_tokens']==sum(counts)-width and
                        type(r['decode_ns'])is int and r['decode_ns']>0 and
                        r['group_level']==(3 if moe or graphs or r['variant'] else 0) and r['grouped_head']==(1 if moe or graphs else r['variant']) and
                        r['execution']==('phase-reference' if moe or graphs or r['variant'] else 'lane-forward'),'unmatched work or dispatch')
                require(not queue_width or ('times' in t and 'predictions' in t), 'missing queue observations')
                require(not (moe or graphs) or r.get('_expert_grouped')is (graphs or bool(r['variant'])), 'missing expert dispatch')
                require(all(x<=n-1 for x,n in zip(t['disagreements'],counts)),'invalid disagreements')
            if moe or graphs:
                require(block[0][1]['predictions']==block[1][1]['predictions']==block[2][1]['predictions'], 'grouped expert arithmetic changed predictions')
            if graphs:
                require(all('_graph' in r for r,t in block), 'missing graph receipt')
            if rep and (not graphs or block[1][0]['_graph']['captures']==0):
                a,b,c=[r for r,t in block]
                gains.append(min(a['decode_ns'],c['decode_ns'])/b['decode_ns']-1)
                rates.append(b['decode_tokens']*1e9/b['decode_ns']);times.append(b['decode_ns'])
                controls.extend([a['decode_ns'],c['decode_ns']]);disagreements+=sum(block[1][1]['disagreements'])
        require(len(times)>=6, 'fewer than six warm measured blocks')
        cv=max(st.pstdev(times)/st.mean(times),st.pstdev(controls)/st.mean(controls))
        summaries.append({'workload':p['workload'],'decode_steps_per_pair':sum(counts)-width,
                          'candidate_tokens_s':distribution(rates),'paired_gain':distribution(gains),
                          'gain_bootstrap_95ci':bootstrap(gains),'max_timing_cv':cv,
                          'candidate_argmax_disagreements':disagreements})
    stable=all(p['max_timing_cv']<=.03 for p in summaries)
    if queue_width:
        steps=sum(p['decode_steps_per_pair'] for p in summaries)
        rates=[];gains=[];latencies=[];control_latencies=[];predictions=[];targets=[];control_rates=[];control_predictions=[]
        from request_latency import latency
        for p in panels: targets.extend(p['forced'])
        cold_blocks=[]
        for rep in range(1,11):
            if graphs and any(p['pairs'][rep*3+1][0]['_graph']['captures'] for p in panels):
                cold_blocks.append(rep)
                continue
            candidate_ns=0;control_ns=0;prediction_rows=[];control_rows=[]
            for panel,p in enumerate(panels):
                a,b,c=p['pairs'][rep*3:rep*3+3]
                candidate_ns+=b[0]['decode_ns'];control_ns+=min(a[0]['decode_ns'],c[0]['decode_ns'])
                prediction_rows.extend(b[1]['predictions']);control_rows.extend(a[1]['predictions'])
                for lane,times in enumerate(b[1]['times']):
                    latencies.append({'request':panel*width+lane,'repetition':rep,'latency':latency(times)})
                    control=a if a[0]['decode_ns']<=c[0]['decode_ns'] else c
                    control_latencies.append({'request':panel*width+lane,'repetition':rep,
                                              'latency':latency(control[1]['times'][lane])})
            rates.append(steps*1e9/candidate_ns);gains.append(control_ns/candidate_ns-1);predictions.append(prediction_rows)
            control_rates.append(steps*1e9/control_ns);control_predictions.append(control_rows)
        require(len(rates)>=6, 'fewer than six fully warm queue blocks')
        return {'format_version':1,'scope':'Cohort CUDA graphs vs identical eager grouped MMA/MoE' if graphs else 'Incremental existing-kernel MoE vs frozen MMA semantics' if moe else 'Same eight requests, fixed-cohort teacher-forced native scaling',
                'graph_comparison':graphs,'cold_repetitions_excluded':cold_blocks,
                'graph_creation_records':[r for p in panels for r,t in p['pairs'] if graphs and r['_graph']['captures']],'moe_comparison':moe,'control_tokens_s':distribution(control_rates),'control_prediction_traces':control_predictions,
                'physical_width':width,'monitor_valid':True,'stable':stable,'decode_steps':steps,'targets':targets,
                'queue_tokens_s':distribution(rates),'queue_gain':distribution(gains),'gain_bootstrap_95ci':bootstrap(gains),
                'control_per_request_latency':control_latencies,'per_request_latency':latencies,'candidate_predictions':predictions,'panels':summaries,
                'performance_gate_passed':stable and st.median(gains)>(0 if moe or graphs else .10) and bootstrap(gains)[0]>0,
                'promotion_ready':False,'limits':['Native forward graphs only; no HTTP comparison' if graphs else 'No serving/graph comparison',
                'Teacher-forced predictions are not generated-task quality']}
    representative=summaries[1]  # Predeclared C/JSON, not selected after observing gains.
    return {'format_version':1,'scope':'Teacher-forced native eager B1 versus grouped dense/controller/head MMA',
            'monitor_valid':True,'stable':stable,'panels':summaries,
            'performance_gate_passed':stable and representative['paired_gain']['median']>.10 and
                representative['gain_bootstrap_95ci'][0]>0 and all(p['paired_gain']['median']>=-.03 for p in summaries),
            'promotion_ready':False,'limits':['Not a CUDA-graph or HTTP comparison','Not generated-task quality',
                'NVML process activity is sampled, not an exhaustive CUDA kernel trace']}
