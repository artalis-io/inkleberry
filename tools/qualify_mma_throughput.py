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


def analyze(records, run):
    require(type(run.get('exit_code')) is int and run['exit_code']==0, 'failed/incomplete process')
    require(run.get('monitor_valid') is True, 'invalid/contended monitoring')
    panels=[];pending=None;last_end=0
    for r in records:
        kind=r.get('kind')
        if kind=='workload':
            require(pending is None and len(panels)<3 and r.get('pair')==len(panels) and
                    r.get('cases')==[[0,2],[3,5],[4,6]][len(panels)],'wrong workload')
            panels.append({'workload':r,'pairs':[],'forced':None})
        elif kind=='forced_tokens':
            require(bool(panels) and panels[-1]['forced'] is None,'unexpected forced sequence')
            targets=r.get('tokens')
            require(isinstance(targets,list) and len(targets)==2 and all(isinstance(t,list) and
                    2<=len(t)<=96 and all(type(x)is int and 0<=x<200058 for x in t) for t in targets),'invalid forced targets')
            panels[-1]['forced']=targets
        elif kind=='pair':
            require(bool(panels) and panels[-1]['forced'] is not None and pending is None and r.get('pass') is True,'bad pair')
            require(all(type(r.get(k)) is int for k in ['variant','repetition','reverse','cancel_lane',
                    'group_level','grouped_head','decode_tokens','decode_ns']), 'invalid integer metadata')
            pending=r
        elif kind=='teacher_forced':
            require(pending is not None,'missing pair')
            for key in ['variant','repetition','reverse']:
                require(r.get(key)==pending.get(key),'mixed receipts')
            require(type(r.get('start_ns'))is int and type(r.get('end_ns'))is int and
                    r['end_ns']-r['start_ns']==pending['decode_ns'] and
                    r['start_ns']>=last_end and r['end_ns']>r['start_ns'],'bad timing boundaries')
            last_end=r['end_ns']
            disagreements=r.get('disagreements')
            require(isinstance(disagreements,list) and len(disagreements)==2 and
                    all(type(x)is int and x>=0 for x in disagreements),'bad disagreement counts')
            require(r['variant']==1 or disagreements==[0,0],'B1 control differs from legacy targets')
            panels[-1]['pairs'].append((pending,r));pending=None
        else:
            raise ValueError('unexpected throughput record')
    require(len(panels)==3 and pending is None,'incomplete panels')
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
                        r['counts']==counts and r['decode_tokens']==sum(counts)-2 and
                        type(r['decode_ns'])is int and r['decode_ns']>0 and
                        r['group_level']==(3 if r['variant'] else 0) and r['grouped_head']==r['variant'] and
                        r['execution']==('phase-reference' if r['variant'] else 'lane-forward'),'unmatched work or dispatch')
                require(all(x<=n-1 for x,n in zip(t['disagreements'],counts)),'invalid disagreements')
            if rep:
                a,b,c=[r for r,t in block]
                gains.append(min(a['decode_ns'],c['decode_ns'])/b['decode_ns']-1)
                rates.append(b['decode_tokens']*1e9/b['decode_ns']);times.append(b['decode_ns'])
                controls.extend([a['decode_ns'],c['decode_ns']]);disagreements+=sum(block[1][1]['disagreements'])
        cv=max(st.pstdev(times)/st.mean(times),st.pstdev(controls)/st.mean(controls))
        summaries.append({'workload':p['workload'],'decode_steps_per_pair':sum(counts)-2,
                          'candidate_tokens_s':distribution(rates),'paired_gain':distribution(gains),
                          'gain_bootstrap_95ci':bootstrap(gains),'max_timing_cv':cv,
                          'candidate_argmax_disagreements':disagreements})
    stable=all(p['max_timing_cv']<=.03 for p in summaries)
    representative=summaries[1]  # Predeclared C/JSON, not selected after observing gains.
    return {'format_version':1,'scope':'Teacher-forced native eager B1 versus grouped dense/controller/head MMA',
            'monitor_valid':True,'stable':stable,'panels':summaries,
            'performance_gate_passed':stable and representative['paired_gain']['median']>.10 and
                representative['gain_bootstrap_95ci'][0]>0 and all(p['paired_gain']['median']>=-.03 for p in summaries),
            'promotion_ready':False,'limits':['Not a CUDA-graph or HTTP comparison','Not generated-task quality',
                'NVML process activity is sampled, not an exhaustive CUDA kernel trace']}
