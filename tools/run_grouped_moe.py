#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Run exact MoE probes against an external frozen B2/B4 isolation campaign."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from run_batch2 import digest,gpu_admission
from qualify_grouped_moe import assess, assess_graph

ROOT=Path(__file__).resolve().parents[1]


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.startswith('{')]



def read_baseline(path,width,long_output=False):
    from qualify_batch2 import analyze_mma_profile
    prior=json.loads((path/'run-report.json').read_text())
    # The validator annotates its working records with decoded timelines.
    # Keep a fresh, undecorated input for the authoritative final comparison.
    analyze_mma_profile(records(path/'run.jsonl'),prior,**({'long_width':width} if long_output else {'queue_width':width}))
    return records(path/'run.jsonl'),prior



def execution_env(gpu,baseline,out,long_output):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
    if long_output:
        env.update(INKLEBERRY_TEST_BATCH2_TASK_PROMPTS=str(baseline/'prompts'),
                   INKLEBERRY_TEST_BATCH2_TASK_OUT=str(out))
    return env


def campaign(model,gpu,pids,baseline,out,width,long_output=False,graphs=False):
    out.mkdir(parents=True,exist_ok=False)
    base_records,prior=read_baseline(baseline,width,long_output)
    target=(f'.build/cohort-graph-long-{width}' if long_output else f'.build/cohort-graph-{width}') if graphs else (f'.build/moe-long-{width}' if long_output else f'.build/moe-group-{width}')
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',target],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=ROOT/target
    files=['test/batch2_native.c','test/moe_grouped.h','test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h',
           'src/engine/engine_forward_phases.h','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu',
           'tools/run_grouped_moe.py','tools/qualify_grouped_moe.py']
    manifest={'width':width,'binary_sha256':digest(binary),'source_sha256':{f:digest(ROOT/f) for f in files},
              'checkpoint_sha256':digest(model/'model-00001-of-00001.safetensors'),
              'tokenizer_sha256':digest(model/'tokenizer.json'),
              'baseline_raw_sha256':digest(baseline/'run.jsonl'),'baseline_report_sha256':digest(baseline/'run-report.json'),
              'gpu_uuid':gpu,'long_output':long_output,'scope':'Natural exact probes/isolation; no performance claim'}
    if graphs:manifest['source_sha256']['test/cohort_graph.h']=digest(ROOT/'test/cohort_graph.h')
    manifest['cohort_graphs']=graphs
    frozen_path=ROOT/('docs/validation/mma-long-output-2026-12-03.json' if long_output else 'docs/validation/mma-scaling-2026-12-03.json')
    frozen=json.loads(frozen_path.read_text())['widths'][str(width)]
    expected_raw=frozen['run_report']['raw_sha256'] if long_output else frozen['isolation']['receipt']['raw_sha256']
    if manifest['baseline_raw_sha256']!=expected_raw:
        raise ValueError('baseline is not the published frozen isolation campaign')
    if any(manifest[k]!=frozen['manifest'][k] for k in ('checkpoint_sha256','tokenizer_sha256')):
        raise ValueError('model differs from frozen baseline')
    if long_output:
        names=('json','copy','code','extraction')
        manifest['prompt_sha256']={name:digest(baseline/'prompts'/f'{i}.txt') for i,name in enumerate(names)}
        if manifest['prompt_sha256']!=frozen['manifest']['prompt_sha256']:
            raise ValueError('long-output prompt inputs differ from frozen corpus')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(active,gpu,'mma-profile',pids,free)
        started=time.monotonic()
        with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
            try:
                process=subprocess.run([str(binary),str(model),'--mma-profile'],cwd=ROOT,timeout=None if graphs else 1800 if long_output else 600,
                    env=execution_env(gpu,baseline,out,long_output),stdout=stdout,stderr=stderr)
                exit_code=process.returncode
            except subprocess.TimeoutExpired:exit_code=-1
        report={'exit_code':exit_code,'seconds':time.monotonic()-started,'resident_pids':pids,
                'source_unchanged':manifest['binary_sha256']==digest(binary) and
                    all(manifest['source_sha256'][f]==digest(ROOT/f) for f in files),
                'raw_sha256':digest(out/'run.jsonl')}
        (out/'run-report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        summary=(assess_graph if graphs else assess)(records(out/'run.jsonl'),report,base_records,prior,width,long_output=long_output)
    except (ValueError,KeyError,TypeError) as exc:
        (out/'validation-error.txt').write_text(str(exc)+'\n');raise
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--resident-pids',type=int,nargs='+',required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--long-output',action='store_true');p.add_argument('--out',type=Path,required=True);p.add_argument('--width',type=int,choices=[2,4],required=True);p.add_argument('--cohort-graphs',action='store_true');a=p.parse_args()
    r=campaign(a.model.resolve(),a.gpu,a.resident_pids,a.baseline.resolve(),a.out.resolve(),a.width,a.long_output,a.cohort_graphs)
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
