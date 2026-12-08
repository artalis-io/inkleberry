#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Pinned M1 correctness qualification; no optimization, service control or forced timeout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from run_batch2 import digest, gpu_admission
from run_grouped_moe import read_baseline
from qualify_batch_executor import assess, assess_incremental, assess_provider, assess_provider_lifecycle, assess_refill, assess_provider_refill, assess_sliced, assess_provider_prefill

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mtp',action='store_true',help='Explicit MTP1 profile; fixed cohort or independent retirement')
    p.add_argument('--sliced-prefill',action='store_true')
    p.add_argument('--refill',action='store_true');p.add_argument('--lifecycle',action='store_true');p.add_argument('--incremental',action='store_true');p.add_argument('--provider',action='store_true');p.add_argument('--long-output',action='store_true');a=p.parse_args()
    if a.mtp and (a.sliced_prefill or a.refill):p.error('MTP1 does not support refill or sliced prefill')
    if a.sliced_prefill and (a.refill or a.lifecycle):p.error('Sliced prefill cannot mix lifecycle modes')
    if a.incremental and a.provider:p.error('Incremental lifecycle is internal only')
    if a.lifecycle and not a.provider:p.error('Provider lifecycle requires --provider')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    baseline,prior=read_baseline(a.baseline,2,a.long_output)
    frozen=json.loads((ROOT/('docs/validation/mma-long-output-2026-12-03.json' if a.long_output else
                            'docs/validation/mma-scaling-2026-12-03.json')).read_text())['widths']['2']
    wanted=frozen['run_report']['raw_sha256'] if a.long_output else frozen['isolation']['receipt']['raw_sha256']
    if digest(a.baseline/'run.jsonl') != wanted:raise ValueError('not the frozen B2 corpus')
    expected=[r['tokens'][r['solo_lane']] for r in baseline
              if r.get('kind')=='profile_trial' and r.get('capture')is True]
    binary=ROOT/('.build/infer-batch-native-shared' if a.provider else '.build/batch-executor-native')
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',str(binary.relative_to(ROOT))],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    files=sorted({*ROOT.glob('src/**/*.c'),*ROOT.glob('src/**/*.h'),*ROOT.glob('cuda/*.cu'),
                  *ROOT.glob('cuda/*.hpp'),*ROOT.glob('cuda/*.cuh'),
                  *ROOT.glob('include/*.h'),ROOT/'test/infer_batch_native.c',ROOT/'test/batch_executor_native.c',ROOT/'test/benchmark_prompts.h',
                  ROOT/'tools/run_batch_executor.py',ROOT/'tools/qualify_batch_executor.py',
                  ROOT/'config/sources.mk',ROOT/'Makefile',ROOT/'mk/qualification.mk'})
    manifest={'binary_sha256':digest(binary),'source_sha256':{str(f.relative_to(ROOT)):digest(f) for f in files},
              'gpu_uuid':a.gpu,'checkpoint_sha256':digest(a.model/'model-00001-of-00001.safetensors'),
              'tokenizer_sha256':digest(a.model/'tokenizer.json'),'long_output':a.long_output,
              'baseline_raw_sha256':wanted,'sliced_prefill':a.sliced_prefill,'incremental':a.incremental,'refill':a.refill,'provider_lifecycle':a.lifecycle or (a.provider and a.refill),'native_scope':'M4.5 provider refill correctness' if a.provider and a.refill else 'M2 provider fixed B2 greedy MMA AR correctness' if a.provider else 'M1 fixed B2 greedy MMA AR correctness only'}
    manifest['execution_profile']='grouped-mma-mtp1-v1' if a.mtp else 'grouped-mma-v1'
    if a.mtp:
        manifest['mtp_sha256']=digest(a.model/'mtp.safetensors')
        manifest['native_scope']=('Public provider' if a.provider else 'Private executor')+' fixed B2 greedy MMA MTP1; no HTTP promotion'
    if a.provider:manifest['provider_sha256']=digest(ROOT/'libinkleberry_backend.so.1')
    for key in ('checkpoint_sha256','tokenizer_sha256'):
        if manifest[key]!=frozen['manifest'][key]:raise ValueError('model differs from frozen corpus')
    command=[str(binary),str(a.model.resolve())]
    if a.long_output:
        prompts=a.baseline.resolve()/'prompts'
        manifest['prompt_sha256']={name:digest(prompts/f'{i}.txt') for i,name in enumerate(('json','copy','code','extraction'))}
        if manifest['prompt_sha256']!=frozen['manifest']['prompt_sha256']:raise ValueError('changed prompts')
        command.append(str(prompts))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(processes,a.gpu,'mma-profile',[],free)
        start=time.monotonic()
        with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu)
            env.pop('INKLEBERRY_BATCH_MTP',None)
            if a.mtp:env['INKLEBERRY_BATCH_MTP']='1'
            env.pop('INKLEBERRY_PROVIDER_PREFILL',None)
            env.pop('INKLEBERRY_PROVIDER_REFILL',None)
            env.pop('INKLEBERRY_BATCH_REFILL',None)
            env.pop('INKLEBERRY_BATCH_INCREMENTAL',None)
            env.pop('INKLEBERRY_BATCH_PREFILL_SLICES',None)
            env.pop('INKLEBERRY_PROVIDER_LIFECYCLE',None)
            if a.lifecycle:env['INKLEBERRY_PROVIDER_LIFECYCLE']='1'
            if a.refill:env['INKLEBERRY_PROVIDER_REFILL' if a.provider else 'INKLEBERRY_BATCH_REFILL']='1'
            if a.sliced_prefill:env['INKLEBERRY_PROVIDER_PREFILL' if a.provider else 'INKLEBERRY_BATCH_PREFILL_SLICES']='1'
            if a.incremental:env['INKLEBERRY_BATCH_INCREMENTAL']='1'
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        run={'exit_code':result.returncode,'seconds':time.monotonic()-start,
             'source_unchanged':digest(binary)==manifest['binary_sha256'] and
                 all(digest(ROOT/f)==v for f,v in manifest['source_sha256'].items()) and
                 (not a.provider or digest(ROOT/'libinkleberry_backend.so.1')==manifest['provider_sha256']),
             'raw_sha256':digest(out/'run.jsonl')}
        (out/'run-report.json').write_text(json.dumps(run,indent=2)+'\n')
    rows=[json.loads(s) for s in (out/'run.jsonl').read_text().splitlines()]
    if a.provider:
        summary=(assess_provider_lifecycle if a.lifecycle else assess_provider)(rows,run,expected,a.long_output,2) if a.mtp else (assess_provider_prefill if a.sliced_prefill else assess_provider_refill if a.refill else assess_provider_lifecycle if a.lifecycle else assess_provider)(rows,run,expected,a.long_output)
    else:
        summary=(assess_incremental if a.incremental else assess)(rows,run,expected,a.long_output,2) if a.mtp else (assess_sliced if a.sliced_prefill else assess_refill if a.refill else assess_incremental if a.incremental else assess)(rows,run,expected,a.long_output)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
