#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Frozen task prompts, independent answer checks, isolated C compiler; native B2 only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from semantic_acceptance import final_answer, check_answer, unique_object, compile_and_test
from qualify_batch2 import analyze_mma_profile, require
from run_batch2 import digest, gpu_admission

ROOT=Path(__file__).resolve().parents[1]
# Expected answers stay in this scorer; the native client receives only these prompts.
CASES={
 'arithmetic':'Compute (83 * 47) - 1296. Return only the integer answer.',
 'negative':'Compute -29 * 8 + 73. Return only the integer answer.',
 'json':'Extract name, quantity and urgent from: customer Raven, quantity 23, urgent yes. Return only one JSON object with exactly those keys; urgent must be a boolean.',
 'code':'Implement C11 function int max_int_array(const int *a, size_t n). Assume n >= 1. Return the largest element, including when every element is negative. Do not modify the array. Return only the complete function and required standard headers; no main or explanation.',
 'copy':'Copy this identifier exactly, preserving case and punctuation. Return only the identifier: Rk9-582_mQ',
 'retrieval':('Record birch has value BIRCH-0000.\n'*180+'Record OBSIDIAN has value TALON-4826.\n'+'Record pine has value PINE-9999.\n'*180+'What is the value of record OBSIDIAN? Return only its exact value.'),
 'prose':'Write one complete paragraph of 40 to 70 words describing a quiet winter harbor. Use ordinary English sentences. No title, bullets or explanation.'}
PAIRS=[[0,1],[2,3],[4,5],[6,0]]


def score(case, answer, image):
    expected={'arithmetic':'2605','negative':'-159','copy':'Rk9-582_mQ','retrieval':'TALON-4826'}
    if case in expected:
        require(answer==expected[case],'incorrect exact answer')
    elif case=='json':
        value=json.loads(answer,object_pairs_hook=unique_object)
        require(isinstance(value,dict) and set(value)=={'name','quantity','urgent'} and
                value['name']=='Raven' and type(value['quantity']) is int and value['quantity']==23 and
                value['urgent'] is True,'incorrect JSON fields/types/values')
    else:
        code=check_answer(case,answer)
        if code is not None:
            compile_and_test(code,image)


def latency(times, peer=None):
    require(isinstance(times,list) and bool(times) and all(type(t)is int and t>0 for t in times) and
            all(a<b for a,b in zip(times,times[1:])),'invalid token timeline')
    intervals=[(b-a)/1e6 for a,b in zip(times,times[1:])]
    def quantile(values,p):
        return sorted(values)[max(0,math.ceil(p*len(values))-1)] if values else None
    steady=intervals[1:]
    result = {'intervals':len(intervals),'first_gap_ms':intervals[0] if intervals else None,
            'p50_ms':quantile(intervals,.5),'p95_ms':quantile(intervals,.95),'p99_ms':quantile(intervals,.99),
            'steady_p50_ms':quantile(steady,.5),'steady_p95_ms':quantile(steady,.95),
            'steady_p99_ms':quantile(steady,.99),'tail_estimate_only':len(steady)<100}
    if peer is not None:
        for name,values in [('both_active',[(b-a)/1e6 for a,b in zip(times[1:],times[2:]) if b<=peer[-1]]),
                            ('solo_tail',[(b-a)/1e6 for a,b in zip(times[1:],times[2:]) if a>=peer[-1]])]:
            result[name]={'intervals':len(values),'p50_ms':quantile(values,.5),'p95_ms':quantile(values,.95),'p99_ms':quantile(values,.99)}
    return result


def assess(out,image,run):
    records=[json.loads(line) for line in (out/'run.jsonl').read_text().splitlines() if line.startswith('{')]
    isolation=analyze_mma_profile(records,run,tasks=True)
    results=[];names=list(CASES)
    for pair,cases in enumerate(PAIRS):
        for lane,index in enumerate(cases):
            for profile in ['legacy','mma']:
                stem=f'{profile}-{pair}-{lane}';row={'case':names[index],'pair':pair,'lane':lane,'profile':profile,'passed':False}
                try:
                    meta=json.loads((out/(stem+'.json')).read_text());raw=(out/(stem+'.txt')).read_text()
                    answer=final_answer(raw,meta);row['answer']=answer
                    require(len(meta['times'])==meta['generated_tokens'],'incomplete timing')
                    row['latency']=latency(meta['times']);score(names[index],answer,image);row['passed']=True
                except (ValueError,OSError,subprocess.SubprocessError) as exc:
                    row['error']=str(exc)
                results.append(row)
    collocated=[];panel=-1;pending=None
    for record in records:
        if record['kind']=='workload':panel+=1
        elif record['kind']=='pair':pending=record
        elif record['kind']=='profile_trial' and record['solo_lane']==-1 and record['cancel_lane']==-1:
            for lane,times in enumerate(record['_times']):
                collocated.append({'pair':panel,'case':names[PAIRS[panel][lane]],'lane':lane,
                                   'repetition':record['repetition'],'latency':latency(times,record['_times'][1-lane]),
                                   'pair_aggregate_decode_tokens_s':pending['decode_tokens']*1e9/pending['decode_ns']})
    return {'suite':'batch2-tasks-v1','assessment_complete':True,'passed':all(r['passed'] for r in results),
            'isolation':isolation,'results':results,'collocated_request_timings':collocated,
            'promotion_ready':False,'manual_review_required':['prose'],
            'scope':'Seven first-execution task prompts; C interface/checker and prose structural checks reuse existing semantic suite. Not broad model quality.',
            'latency_scope':'Native token-ready timestamps; first MMA gap includes peer prefill/handoff. Shared-GPU latency observations, not qualified HTTP performance.'}


def campaign(model,gpu,pids,out,image):
    out.mkdir(parents=True,exist_ok=False)
    image_id=subprocess.check_output(['docker','image','inspect',image,'--format={{.Id}}'],text=True,timeout=30).strip()
    prompts=out/'prompts';prompts.mkdir()
    for i,prompt in enumerate(CASES.values()):(prompts/f'{i}.txt').write_text(prompt)
    manifest={'suite':'batch2-tasks-v1','code_image_id':image_id,'prompt_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in CASES.items()},
              'pairs':PAIRS,'output_budget':2048,'started_at':time.time(),'assessment_complete':False}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a','.build/batch2-tasks'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=ROOT/'.build/batch2-tasks'
    manifest.update(binary_sha256=digest(binary),checkpoint_sha256=digest(model/'model-00001-of-00001.safetensors'),
                    tokenizer_sha256=digest(model/'tokenizer.json'),
                    source_sha256={n:digest(ROOT/n) for n in ['test/batch2_native.c','test/batch2_tasks.h','tools/run_batch2_tasks.py','tools/qualify_batch2.py','tools/semantic_acceptance.py']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(active,gpu,'mma-profile',pids,free)
        start=time.monotonic()
        with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
            p=subprocess.run([str(binary),str(model),'--mma-profile'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,INKLEBERRY_TEST_BATCH2_TASK_PROMPTS=str(prompts),INKLEBERRY_TEST_BATCH2_TASK_OUT=str(out)),stdout=stdout,stderr=stderr)
        run={'exit_code':p.returncode,'seconds':time.monotonic()-start,'execution_scope':'shared_correctness_only',
             'gpu_uuid':gpu,'resident_pids':pids,'free_mib_before':free,'raw_sha256':digest(out/'run.jsonl')}
        (out/'run-report.json').write_text(json.dumps(run,indent=2)+'\n')
    report=assess(out,image_id,run)
    (out/'assessment.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--resident-pids',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--code-image',required=True);a=p.parse_args()
    try:r=campaign(a.model,a.gpu,a.resident_pids,a.out.resolve(),a.code_image)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:raise SystemExit(str(exc)) from exc
    print(json.dumps({'passed':r['passed'],'cases':len(r['results']),'failures':[x for x in r['results'] if not x['passed']]}))
    raise SystemExit(0 if r['passed'] else 1)


if __name__=='__main__':main()
