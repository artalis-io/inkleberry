#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Validate the native B2 greedy one-proposal frontier, not a speed promotion."""
from qualify_batch2 import require,analyze_mma_profile


def assess(records,run,baseline,baseline_run,learned=False,long_output=False,row_attention=False,spec_graphs=False):
    require(run.get('exit_code')==0 and type(run.get('exit_code'))is int and
            run.get('source_unchanged')is True,'failed native process or changed source')
    analyze_mma_profile(baseline,baseline_run,**({"long_width":2} if long_output else {"queue_width":2}))
    cases=[[0,1],[2,3]] if long_output else [[0,1],[2,3],[4,5],[6,0]]
    cancel_at=1024 if long_output else 4
    expected=[]
    for r in baseline:
        if r.get('kind')=='profile_trial' and r.get('capture')is True:
            expected.append(r['tokens'][r['solo_lane']])
    panels=[]
    for r in records:
        if r.get('kind')=='workload':
            require(len(panels)<len(cases) and r.get('pair')==len(panels) and
                    r.get('cases')==cases[len(panels)] and
                    r.get('physical_width')==2,'wrong workload')
            panels.append([])
        else:
            require(panels and r.get('kind')=='spec_trial','unexpected frontier record')
            panels[-1].append(r)
    require(len(panels)==len(cases),'missing workloads')
    lookups=0;learned_offered=0;learned_accepted=0;graph_captures=0;graph_launches=0
    policies=5 if learned else 4
    for p,trials in enumerate(panels):
        require(len(trials)==1+6*policies,'incomplete accept/reject/order/cancellation schedule')
        reference=trials[0]
        require(reference.get('temporal')==1 and reference.get('capture')is True and
                reference.get('tokens')==expected[p*2:p*2+2],'AR reference differs from frozen MMA')
        schedule=[(1,0,0,-1,True)]+[(2,policy,order,cancel,False)
            for order in range(2) for policy in range(policies) for cancel in (-1,0,1)]
        for r,(temporal,policy,order,cancel,capture) in zip(trials,schedule):
            require(all(type(r.get(k))is int for k in ('pair','temporal','proposal','reverse','cancel_lane')) and
                    r.get('capture')is capture and r.get('row_attention',False)is row_attention and r.get('pair')==p and r.get('pass')is True and
                    (r.get('temporal'),r.get('proposal'),r.get('reverse'),r.get('cancel_lane'),r.get('capture'))==
                    (temporal,policy,order,cancel,capture),'wrong trial')
            graph=spec_graphs and not capture
            require(r.get('graphs',False)is graph,'wrong graph dispatch')
            if spec_graphs:
                require(type(r.get('graph_launches'))is int and type(r.get('graph_captures'))is int and
                        r['graph_launches']==(r['steps'] if graph else 0) and
                        0<=r['graph_captures']<=r['graph_launches'],'missing graph execution')
                graph_captures+=r['graph_captures'];graph_launches+=r['graph_launches']
            tokens=[t[:cancel_at] if i==cancel else t for i,t in enumerate(reference['tokens'])]
            require(isinstance(r.get('tokens'),list) and all(isinstance(t,list) and
                    all(type(x)is int for x in t) for t in r['tokens']) and r['tokens']==tokens and isinstance(r.get('counts'),list) and
                    all(type(n)is int for n in r['counts']) and r['counts']==list(map(len,tokens)),
                    'speculation changed committed tokens')
            require(all(type(r.get(k))is int and r[k]>=0 for k in
                        ('steps','offered','accepted','lookup_hits','emitted','decode_ns')) and
                    r['decode_ns']>0 and r['emitted']==sum(map(len,tokens))-2 and
                    r['accepted']<=r['offered'] and r['lookup_hits']<=r['offered'] and
                    (max(map(len,tokens))-1+temporal-1)//temporal <= r['steps'] <= max(map(len,tokens))-1,
                    'invalid work counters')
            if learned:
                require(type(r.get('draft_checks'))is int and r['draft_checks']==(r['emitted'] if capture else r['offered'] if policy==4 else 0), 'missing independent draft-state checks')
            if policy==4:
                learned_offered+=r['offered'];learned_accepted+=r['accepted']
            if temporal==1:require(r['offered']==r['accepted']==r['lookup_hits']==0,'AR proposed drafts')
            elif policy==0:require(r['accepted']==r['offered']>0,'forced matching proposals rejected')
            elif policy==1:require(r['accepted']==0 and r['offered']>0,'forced wrong proposals accepted')
            elif policy==3:lookups+=r['lookup_hits']
            if temporal==2:
                require((r['emitted']+1)//2 <= r['offered'] <= r['emitted'], 'impossible proposal count')
    if spec_graphs:require(0<graph_captures<=16 and graph_launches>graph_captures,'missing bounded graph reuse')
    return {'passed':True,'native_trials':len(cases)*(1+6*policies),'frozen_ar_references':2*len(cases),'long_output':long_output,'row_attention':row_attention,'speculative_graphs':spec_graphs,'graph_captures':graph_captures,'graph_launches':graph_launches,'lookup_hits':lookups,'learned_offered':learned_offered,'learned_accepted':learned_accepted,
            'promotion_ready':False,'scope':'B2 greedy one-proposal temporal verification only',
            'pending':([] if learned else ['Learned DSpark drafts'])+['Sampled decoding','Matched monitored performance']+
                       ([] if long_output else ['Long-output qualification'])+
                       ['Reserved-context qualification']+
                       (['Serving integration'] if spec_graphs else ['Speculative graphs and serving'])}
