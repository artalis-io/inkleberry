#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Matched natural-output eager AR/spec/AR qualification-client timing."""
import hashlib
import json
import statistics as st
from qualify_batch2 import require,distribution
from qualify_mma_throughput import bootstrap
from request_latency import latency


def analyze(records,run,frozen,long_output=False,row_attention=False):
    require(run.get('exit_code')==0 and run.get('monitor_valid')is True,'failed or contended run')
    panels=[]
    cases=[[0,1],[2,3]] if long_output else [[0,1],[2,3],[4,5],[6,0]]
    for r in records:
        if r.get('kind')=='workload':
            require(len(panels)<len(cases) and r.get('cases')==cases[len(panels)],'wrong workload')
            panels.append([])
        else:
            require(panels and r.get('kind')=='spec_trial' and r.get('pass')is True and r.get('row_attention',False)is row_attention,'bad trial')
            panels[-1].append(r)
    require(len(panels)==len(cases) and all(len(p)==22 for p in panels),'missing bracketed trials')
    baselines=[];cold=[]
    for p in panels:
        ref=p[0];require(ref.get('capture')is True and ref.get('round')==-1,'bad reference')
        baselines.extend(ref['tokens'])
        for rep in range(7):
            for slot,r in enumerate(p[1+rep*3:4+rep*3]):
                require(r.get('round')==rep and r.get('slot')==slot and r.get('reverse')==rep%2 and
                        r.get('cancel_lane')==-1 and r.get('capture')is False and
                        r.get('temporal')==(2 if slot==1 else 1) and r.get('proposal')==(4 if slot==1 else 0) and
                        r.get('tokens')==ref['tokens'] and r.get('emitted')==sum(map(len,ref['tokens']))-2 and
                        type(r.get('decode_ns'))is int and r['decode_ns']>0,'unmatched work or outputs')
                require(r.get('draft_checks')==(r.get('offered') if slot==1 else 0),'missing learned checks')
                require(len(r.get('times',[]))==2 and all(len(t)==len(ids) for t,ids in zip(r['times'],ref['tokens'])),'bad timelines')
                for t in r['times']:latency(t)
    require([hashlib.sha256(json.dumps(t,**({'separators':(',',':')} if long_output else {})).encode()).hexdigest() for t in baselines]==([frozen['natural_mma_tokens_sha256'][str(i)] for i in range(4)] if long_output else frozen['natural_output_sha256']),
            'reference differs from frozen MMA')
    candidates=[];controls=[];gains=[];tails=[];control_tails=[];offered=accepted=0
    for rep in range(1,7):
        c_ns=s_ns=steps=0
        for panel,p in enumerate(panels):
            a,b,c=p[1+rep*3:4+rep*3]
            c_ns+=min(a['decode_ns'],c['decode_ns']);s_ns+=b['decode_ns'];steps+=b['emitted']
            offered+=b['offered'];accepted+=b['accepted']
            require(0<=b['accepted']<=b['offered'],'bad acceptance')
            ctrl=a if a['decode_ns']<=c['decode_ns'] else c
            tails.extend({'request':panel*2+i,'repetition':rep,'latency':latency(t)} for i,t in enumerate(b['times']))
            control_tails.extend({'request':panel*2+i,'repetition':rep,'latency':latency(t)} for i,t in enumerate(ctrl['times']))
        candidates.append(steps*1e9/s_ns);controls.append(steps*1e9/c_ns);gains.append(c_ns/s_ns-1)
    stable=max(st.pstdev(candidates)/st.mean(candidates),st.pstdev(controls)/st.mean(controls))<=.03
    return {'scope':'Natural B2 eager native qualification-client timing; no graphs or HTTP',
            'promotion_ready':False,'long_output':long_output,'row_attention':row_attention,'stable':stable,'queue_tokens_s':distribution(candidates),
            'control_tokens_s':distribution(controls),'queue_gain':distribution(gains),'gain_bootstrap_95ci':bootstrap(gains),
            'per_request_latency':tails,'control_per_request_latency':control_tails,'learned_offered':offered,
            'learned_accepted':accepted,'acceptance_rate':accepted/offered if offered else 0,
            'performance_gate_passed':stable and st.median(gains)>0 and bootstrap(gains)[0]>0,
            'limits':['Correctness instrumentation included','Long natural outputs' if long_output else 'Short capped natural outputs','No speculative graphs or serving']}
