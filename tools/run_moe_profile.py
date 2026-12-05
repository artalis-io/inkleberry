#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Observe frozen B4 behavior; separate timing/routing, explicit resident admission."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from analyze_moe_profile import validate_native
from nvml_batch_monitor import Monitor
from run_batch2 import digest, gpu_admission
from run_mma_long import CASES
from run_mma_throughput import peers

ROOT=Path(__file__).resolve().parents[1]


def descendants(pid):
    found={pid};todo=[pid]
    while todo:
        path=Path(f'/proc/{todo.pop()}/task')
        try:tasks=list(path.iterdir())
        except FileNotFoundError:continue
        for task in tasks:
            try:children=(task/'children').read_text().split()
            except FileNotFoundError:continue
            for child in map(int,children):
                if child not in found:found.add(child);todo.append(child)
    return found


def campaign(model,gpu,pids,baseline,out,mode,grouped_experts=False):
    out.mkdir(parents=True,exist_ok=False)
    original=json.loads((baseline/'manifest.json').read_text())
    expected_prompts={k:__import__('hashlib').sha256(v.encode()).hexdigest() for k,v in CASES}
    if original['width']!=4 or original['prompt_sha256']!=expected_prompts:
        raise ValueError('baseline is not the frozen B4 long corpus')
    result=json.loads((baseline/'assessment.json').read_text())
    if result.get('passed')is not True:raise ValueError('baseline qualification did not pass')
    if grouped_experts and mode!='timing':raise ValueError('grouped routing is checked by exact operator probes, not the B1 route observer')
    target='.build/moe-group-timing' if grouped_experts else f'.build/moe-{mode}'
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',target],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=ROOT/target
    files=['test/batch2_native.c','test/moe_observer.h','test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h','test/batch2_tasks.h',
           'src/engine/engine_forward_phases.h','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu',
           'tools/run_moe_profile.py','tools/analyze_moe_profile.py']
    if grouped_experts:files.extend(['test/moe_grouped.h','tools/qualify_grouped_moe.py'])
    manifest={'grouped_experts':grouped_experts,'mode':mode,'binary_sha256':digest(binary),'source_sha256':{f:digest(ROOT/f) for f in files},
              'checkpoint_sha256':digest(model/'model-00001-of-00001.safetensors'),
              'tokenizer_sha256':digest(model/'tokenizer.json'),'gpu_uuid':gpu,
              'baseline_manifest_sha256':digest(baseline/'manifest.json'),'baseline_path':str(baseline),
              'frozen_binary_sha256':original['binary_sha256'],'windows':[16,1024,2048,4096],
              'steps_per_window':8,'prompt_sha256':expected_prompts,'started_at':time.time()}
    for key in ('checkpoint_sha256','tokenizer_sha256'):
        if manifest[key]!=original[key]:raise ValueError('model differs from frozen baseline')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    command=[str(binary),str(model),'--mma-profile']
    if mode=='timing':
        command=['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none',
                 '--capture-range=cudaProfilerApi','--capture-range-end=repeat:4','--stats=false',
                 '--force-overwrite=false','--output='+str(out/'capture')]+command
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(active,gpu,'mma-profile',pids,free)
        monitor=Monitor(gpu);samples=[];foreign=[];telemetry=[];owners=set();seen=False;errors=[];max_gap=0.;last=time.monotonic()
        def poll():
            nonlocal seen,max_gap,last
            now=time.monotonic();max_gap=max(max_gap,now-last);last=now
            batch=monitor.processes();samples.extend(batch)
            foreign.extend(s for s in batch if s['pid'] not in owners and any(s[k] for k in ('smUtil','memUtil','encUtil','decUtil')))
            seen |= any(s['pid'] in owners and (s['smUtil'] or s['memUtil']) for s in batch)
            if not telemetry or time.monotonic_ns()-telemetry[-1]['monotonic_ns']>=1000000000:telemetry.append(monitor.telemetry())
        try:
            for _ in range(20):poll();time.sleep(.1)
            if foreign:raise ValueError('foreign GPU activity before profiling')
            started=time.monotonic()
            with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
                process=subprocess.Popen(command,cwd=ROOT,start_new_session=True,stdout=stdout,stderr=stderr,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,INKLEBERRY_TEST_BATCH2_TASK_PROMPTS=str(baseline/'prompts'),
                             INKLEBERRY_TEST_BATCH2_TASK_OUT=str(out)))
                try:
                    while process.poll() is None:
                        owners.update(descendants(process.pid));poll()
                        if time.monotonic()-started>1800:raise TimeoutError('observer timeout')
                        time.sleep(.1)
                except Exception as exc:
                    errors.append(str(exc))
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
            for _ in range(20):poll();time.sleep(.1)
            report={'exit_code':process.returncode,'seconds':time.monotonic()-started,'owner_pids':sorted(owners),
                    'resident_pids':pids,'foreign_activity':foreign,'own_activity_seen':seen,
                    'max_poll_gap_seconds':max_gap,'errors':errors,'process_snapshot_unchanged':peers(gpu)==sorted(set(pids))}
        finally:
            monitor.close();(out/'process-samples.json').write_text(json.dumps(samples)+'\n')
            (out/'telemetry.json').write_text(json.dumps(telemetry)+'\n')
    report['monitor_valid']=not foreign and seen and not errors and max_gap<=1.5 and report['process_snapshot_unchanged']
    report['frozen_output_sha256']={}
    report['frozen_outputs_match']=True
    for profile in ('legacy','mma'):
        for lane in range(4):
            name=f'{profile}-0-{lane}.txt'
            value=digest(out/name) if (out/name).is_file() else None
            report['frozen_output_sha256'][name]=value
            report['frozen_outputs_match'] &= value==digest(baseline/name)
    report['source_unchanged']=manifest['binary_sha256']==digest(binary) and all(manifest['source_sha256'][f]==digest(ROOT/f) for f in files)
    report['raw_sha256']=digest(out/'run.jsonl')
    (out/'run-report.json').write_text(json.dumps(report,indent=2)+'\n')
    records=[json.loads(s) for s in (out/'run.jsonl').read_text().splitlines() if s.startswith('{')]
    validate_native(records,report)
    if not report['monitor_valid']:raise ValueError('monitor did not qualify capture')
    if mode=='timing':
        for i in range(1,5):
            subprocess.run(['nsys','export','--type=sqlite','--output='+str(out/f'capture.{i}.sqlite'),str(out/f'capture.{i}.nsys-rep')],check=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--resident-pids',type=int,nargs='+',required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['timing','routing'],required=True);p.add_argument('--grouped-experts',action='store_true');a=p.parse_args()
    r=campaign(a.model.resolve(),a.gpu,a.resident_pids,a.baseline.resolve(),a.out.resolve(),a.mode,a.grouped_experts)
    print(json.dumps({'mode':a.mode,'frozen_outputs_match':r['frozen_outputs_match'],'monitor_valid':r['monitor_valid']}))


if __name__=='__main__':main()
