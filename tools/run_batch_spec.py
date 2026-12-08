#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Pinned native verification frontier; no services stopped and no forced GPU timeout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from run_batch2 import digest,gpu_admission
from run_grouped_moe import read_baseline,execution_env
from qualify_batch_spec import assess
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resident-pids',type=int,nargs='*',default=[])
    p.add_argument('--learned',action='store_true',help='Include isolated DSpark proposals and AR-prefix proposal checks')
    p.add_argument('--spec-graphs',action='store_true',help='Capture fixed B2 per-row target and head')
    p.add_argument('--row-attention',action='store_true',help='Use existing attention per temporal row')
    p.add_argument('--trace',action='store_true',help='Read-only first-32-position long diagnostic; not performance')
    p.add_argument('--long-output',action='store_true',help='Use the frozen 8192-budget corpus and late cancellation')
    a=p.parse_args()
    if a.long_output and not a.learned:p.error('--long-output requires --learned')
    if a.row_attention and (not a.learned or a.trace):p.error('--row-attention requires --learned and excludes --trace')
    if a.trace and not a.long_output:p.error('--trace requires --long-output')
    if a.spec_graphs and (not a.row_attention or not a.learned or a.trace):p.error('--spec-graphs requires --row-attention --learned and excludes --trace')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    baseline,prior=read_baseline(a.baseline.resolve(),2,a.long_output)
    frozen=json.loads((ROOT/('docs/validation/mma-long-output-2026-12-03.json' if a.long_output else 'docs/validation/mma-scaling-2026-12-03.json')).read_text())['widths']['2']
    expected_raw=frozen['run_report']['raw_sha256'] if a.long_output else frozen['isolation']['receipt']['raw_sha256']
    if digest(a.baseline/'run.jsonl')!=expected_raw:
        raise ValueError('baseline is not the frozen short MMA reference')
    target=('.build/batch-spec-graph-long' if a.long_output else '.build/batch-spec-graph') if a.spec_graphs else ('.build/batch-spec-row-long' if a.long_output else '.build/batch-spec-row') if a.row_attention else '.build/batch-spec-trace' if a.trace else '.build/batch-spec-long' if a.long_output else '.build/batch-spec-mtp' if a.learned else '.build/batch-spec'
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',target],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    files=['test/batch2_native.c','test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h','test/batch2_state.h','test/moe_grouped.h',
           'test/batch_spec.h','test/batch2_tasks.h','test/batch_spec_policy.h','src/engine/engine_forward_phases.h',
           'cuda/kernels_dspark.cu','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu',
           'tools/run_batch_spec.py','tools/qualify_batch_spec.py']
    manifest={'binary_sha256':digest(ROOT/target),'source_sha256':{f:digest(ROOT/f) for f in files},
              'checkpoint_sha256':digest(a.model/'model-00001-of-00001.safetensors'),
              'tokenizer_sha256':digest(a.model/'tokenizer.json'),'gpu_uuid':a.gpu,
              'scope':'Greedy B2 one-proposal correctness; oracle proposals are not performance evidence'}
    manifest['learned']=a.learned
    manifest['long_output']=a.long_output
    manifest['trace']=a.trace
    manifest['row_attention']=a.row_attention
    manifest['speculative_graphs']=a.spec_graphs
    if a.spec_graphs:manifest['source_sha256']['test/cohort_graph.h']=digest(ROOT/'test/cohort_graph.h')
    if a.row_attention:manifest['source_sha256']['test/batch_spec_attention.h']=digest(ROOT/'test/batch_spec_attention.h')
    if a.row_attention:manifest['source_sha256']['src/engine/batch_row_attention.h']=digest(ROOT/'src/engine/batch_row_attention.h')
    if a.trace:manifest['source_sha256']['test/batch_spec_trace.h']=digest(ROOT/'test/batch_spec_trace.h')
    if a.long_output:
        names=('json','copy','code','extraction')
        manifest['prompt_sha256']={name:digest(a.baseline/'prompts'/f'{i}.txt') for i,name in enumerate(names)}
        if manifest['prompt_sha256']!=frozen['manifest']['prompt_sha256']:raise ValueError('long prompts changed')
    if a.learned:
        manifest['mtp_sha256']=digest(a.model/'mtp.safetensors')
        manifest['source_sha256']['test/batch_mtp_state.h']=digest(ROOT/'test/batch_mtp_state.h')
        manifest['source_sha256']['src/engine/batch_mtp.h']=digest(ROOT/'src/engine/batch_mtp.h')
    for k in ('checkpoint_sha256','tokenizer_sha256'):
        if manifest[k]!=frozen['manifest'][k]:raise ValueError('model differs from frozen reference')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(active,a.gpu,'mma-profile',a.resident_pids,free)
        env=execution_env(a.gpu,a.baseline.resolve(),out,a.long_output)
        if a.trace:env['INKLEBERRY_TEST_BATCH2_OUT']=str(out)
        started=time.monotonic()
        with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
            result=subprocess.run([str(ROOT/target),str(a.model.resolve()),'--spec-frontier'],cwd=ROOT,
                                  env=env,stdout=stdout,stderr=stderr)
        run={'exit_code':result.returncode,'seconds':time.monotonic()-started,
             'source_unchanged':manifest['binary_sha256']==digest(ROOT/target) and
                all(digest(ROOT/f)==v for f,v in manifest['source_sha256'].items()),
             'raw_sha256':digest(out/'run.jsonl')}
        (out/'run-report.json').write_text(json.dumps(run,indent=2)+'\n')
    records=[json.loads(s) for s in (out/'run.jsonl').read_text().splitlines() if s.startswith('{')]
    summary=assess(records,run,baseline,prior,a.learned,a.long_output,a.row_attention,a.spec_graphs)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))


if __name__=='__main__':main()
