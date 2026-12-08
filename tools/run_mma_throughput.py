#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Monitored, teacher-forced throughput with explicitly admitted resident processes.
No process stops, service changes, power/clock changes or automatic retries.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from nvml_batch_monitor import Monitor, foreign_activity
from qualify_mma_throughput import analyze
from run_batch2 import digest

ROOT=Path(__file__).resolve().parents[1]


def peers(gpu):
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return sorted({int(line.split(',')[1].strip()) for line in text.splitlines() if line.split(',')[0].strip()==gpu})


def campaign(model,gpu,expected,out,queue_width=None,moe=False,graphs=False,spec=False,long_baseline=None,row_attention=False,spec_graphs=False):
    out.mkdir(parents=True,exist_ok=False)
    if spec and (moe or graphs or queue_width!=2):raise ValueError('speculation requires a separate B2 campaign')
    if moe and graphs:raise ValueError('separate MoE and graph comparisons')
    if (moe or graphs) and queue_width not in (2,4):raise ValueError('MoE comparison requires B2 or B4')
    target=('.build/batch-spec-graph-long' if long_baseline else '.build/batch-spec-graph') if spec_graphs else ('.build/batch-spec-row-long' if long_baseline else '.build/batch-spec-row') if row_attention else '.build/batch-spec-long' if long_baseline else '.build/batch-spec-mtp' if spec else f'.build/cohort-graph-{queue_width}' if graphs else f'.build/moe-bench-{queue_width}' if moe else f'.build/batch-queue-{queue_width}' if queue_width else '.build/batch2-native'
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',target],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=ROOT/target
    manifest={'binary_sha256':digest(binary),'checkpoint_sha256':digest(model/'model-00001-of-00001.safetensors'),
              'tokenizer_sha256':digest(model/'tokenizer.json'),'gpu_uuid':gpu,
              'source_sha256':{name:digest(ROOT/name) for name in ['test/batch2_native.c','test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h',
               'src/engine/engine_forward_phases.h','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu',
               'tools/nvml_batch_monitor.py','tools/run_mma_throughput.py','tools/qualify_mma_throughput.py']},
              'predeclared':{'representative_cases':[3,5],'max_timing_cv':.03,'median_gain_min_exclusive':.10,
                             'bootstrap_samples':10000,'repetitions_per_pair':10,'campaigns':2,
                             'control':'Independent full eager B1 forwards, B1 head',
                             'candidate':'Grouped dense/controller/head MMA','tokens':'Identical teacher-forced targets'}}
    manifest['queue_width']=queue_width
    if queue_width:
        manifest['predeclared']['queue']=[0,1,2,3,4,5,6,0]
        manifest['predeclared']['representative_cases']='whole eight-request queue'
        manifest['source_sha256']['test/batch2_token_clock.h']=digest(ROOT/'test/batch2_token_clock.h')
        manifest['source_sha256']['tools/request_latency.py']=digest(ROOT/'tools/request_latency.py')
    manifest['moe_comparison']=moe
    frozen=None
    if moe or graphs or spec:
        frozen=json.loads((ROOT/('docs/validation/mma-long-output-2026-12-03.json' if long_baseline else 'docs/validation/mma-scaling-2026-12-03.json')).read_text())['widths'][str(queue_width)]
        manifest['source_sha256']['test/moe_grouped.h']=digest(ROOT/'test/moe_grouped.h')
        manifest['frozen_binary_sha256']=frozen['manifest']['binary_sha256']
        manifest['frozen_prediction_sha256']=frozen['natural_mma_tokens_sha256'] if long_baseline else frozen['prediction_sha256']
        manifest['predeclared'].update(control='Frozen MMA mathematics, per-lane experts',
            candidate='Same with existing grouped expert kernels',median_gain_min_exclusive=0,
            gate_scope='Incremental repeatable gain, not the original overall >10% gate')
        for key in ('checkpoint_sha256','tokenizer_sha256'):
            if manifest[key]!=frozen['manifest'][key]:raise ValueError('model differs from frozen baseline')
        for name in ('src/engine/engine_forward_phases.h','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu'):
            if manifest['source_sha256'][name]!=frozen['manifest']['source_sha256'][name]:raise ValueError('frozen model/kernel source changed')
    manifest['graph_comparison']=graphs
    if graphs:
        manifest['source_sha256']['test/cohort_graph.h']=digest(ROOT/'test/cohort_graph.h')
        manifest['predeclared'].update(control='Identical eager grouped MMA/MoE',
            candidate='Same forward captured by mask/order/lane mapping',
            warm_policy='Exclude blocks with graph creation; require >=6 warm samples; retain all cold records')
    manifest['speculation']=spec
    manifest['row_attention']=row_attention
    manifest['speculative_graphs']=spec_graphs
    if spec_graphs:manifest['source_sha256']['test/cohort_graph.h']=digest(ROOT/'test/cohort_graph.h')
    if row_attention:manifest['source_sha256']['test/batch_spec_attention.h']=digest(ROOT/'test/batch_spec_attention.h')
    if row_attention:manifest['source_sha256']['src/engine/batch_row_attention.h']=digest(ROOT/'src/engine/batch_row_attention.h')
    if long_baseline:
        from run_grouped_moe import read_baseline
        read_baseline(long_baseline,2,True)
        if digest(long_baseline/'run.jsonl')!=frozen['run_report']['raw_sha256']:raise ValueError('long baseline changed')
        names=('json','copy','code','extraction')
        manifest['prompt_sha256']={name:digest(long_baseline/'prompts'/f'{i}.txt') for i,name in enumerate(names)}
        if manifest['prompt_sha256']!=frozen['manifest']['prompt_sha256']:raise ValueError('long prompts changed')
        manifest['long_output']=True
        manifest['predeclared'].update(queue=[0,1,2,3],representative_cases='four frozen long-output tasks')
        manifest['source_sha256']['test/batch2_tasks.h']=digest(ROOT/'test/batch2_tasks.h')
    if spec:
        for name in ('test/batch_spec.h','test/batch_spec_policy.h','test/batch_mtp_state.h','src/engine/batch_mtp.h','tools/qualify_batch_spec_timing.py'):
            manifest['source_sha256'][name]=digest(ROOT/name)
        manifest['mtp_sha256']=digest(model/'mtp.safetensors')
        manifest['predeclared'].update(control='Grouped greedy AR, draft computation/commit disabled',
            candidate='One learned DSpark proposal per lane, greedy temporal verification',repetitions_per_pair=6,
            tokens='Identical complete capped natural outputs; correctness instrumentation included')
    if spec_graphs:
        manifest['predeclared'].update(control='Identical learned eager speculation with per-row attention',candidate='Same target and LM head captured; draft/verify/publication eager',warmup_rounds=2,repetitions_per_pair=6)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    results=[]
    import fcntl  # Linux operator tool; validators remain importable elsewhere.
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for trial in range(2):
            root=out/str(trial);root.mkdir()
            if peers(gpu)!=sorted(set(expected)):
                raise ValueError('resident process snapshot changed')
            monitor=Monitor(gpu);telemetry=[];samples=[];foreign=[];errors=[];owner_seen=False
            last_poll=time.monotonic();max_gap=0.0
            def poll(owner):
                nonlocal owner_seen,last_poll,max_gap
                now=time.monotonic();max_gap=max(max_gap,now-last_poll);last_poll=now
                if max_gap>1.5 and 'monitor polling gap' not in errors:
                    errors.append('monitor polling gap')
                batch=monitor.processes();samples.extend(batch);foreign.extend(foreign_activity(batch,owner))
                owner_seen |= any(s['pid']==owner and (s['smUtil'] or s['memUtil']) for s in batch)
                if not telemetry or time.monotonic_ns()-telemetry[-1]['monotonic_ns']>=500000000:
                    telemetry.append(monitor.telemetry())
            try:
                for _ in range(20):
                    poll(None);time.sleep(.1)
                if foreign:
                    raise ValueError('resident process activity detected during preflight')
                if telemetry[-1]['memory_free_bytes']<32*1024**3:
                    raise ValueError('less than 32 GiB free before loading')
                begin=time.monotonic()
                with (root/'run.jsonl').open('x') as stdout,(root/'run.stderr').open('x') as stderr:
                    process=subprocess.Popen([str(binary),str(model),'--spec-timing' if spec else '--mma-throughput'],cwd=ROOT,
                                             env=(dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,INKLEBERRY_TEST_BATCH2_TASK_PROMPTS=str(long_baseline/'prompts'),INKLEBERRY_TEST_BATCH2_TASK_OUT=str(root)) if long_baseline else dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)),stdout=stdout,stderr=stderr)
                    try:
                        while process.poll() is None:
                            poll(process.pid);time.sleep(.1)
                    except Exception as exc:
                        errors.append(str(exc))
                    finally:
                        process.wait()  # Never abandon or force-kill queued CUDA work.
                for _ in range(20):
                    poll(process.pid);time.sleep(.1)
                report={'exit_code':process.returncode,'seconds':time.monotonic()-begin,'owner_pid':process.pid,
                        'resident_pids':expected,'owner_samples_observed':owner_seen,'foreign_activity':foreign,
                        'max_poll_gap_seconds':max_gap,
                        'monitor_errors':errors,'process_snapshot_unchanged':peers(gpu)==sorted(set(expected)),
                        'raw_sha256':digest(root/'run.jsonl')}
                report['monitor_valid']=not foreign and not errors and owner_seen and report['process_snapshot_unchanged']
                (root/'run-report.json').write_text(json.dumps(report,indent=2)+'\n')
                records=[json.loads(line) for line in (root/'run.jsonl').read_text().splitlines() if line.startswith('{')]
                try:
                    if spec:
                        from qualify_batch_spec_timing import analyze as spec_analyze
                        summary=spec_analyze(records,report,frozen,bool(long_baseline),row_attention,spec_graphs)
                    else:
                        summary=analyze(records,report,queue_width=queue_width,moe=moe,graphs=graphs)
                    if moe or graphs:
                        import hashlib
                        for rows in summary['control_prediction_traces']:
                            if [hashlib.sha256(json.dumps(row).encode()).hexdigest() for row in rows]!=frozen['prediction_sha256']:
                                raise ValueError('MMA control differs from frozen prediction traces')
                        summary['frozen_controls_match']=True
                    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
                    results.append(summary)
                except ValueError as exc:
                    (root/'validation-error.txt').write_text(str(exc)+'\n')
                    raise
            finally:
                (root/'process-samples.json').write_text(json.dumps(samples)+'\n')
                (root/'telemetry.json').write_text(json.dumps(telemetry)+'\n')
                monitor.close()
    final={'completed':True,'performance_gate_passed':all(r['performance_gate_passed'] for r in results),
           'promotion_ready':False,'runs':results}
    (out/'summary.json').write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
    return final


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--gpu',required=True)
    p.add_argument('--resident-pids',type=int,nargs='*',default=[]);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--queue-width',type=int,choices=[2,4,8])
    p.add_argument('--moe',action='store_true',help='Incremental existing-kernel expert grouping vs frozen MMA')
    p.add_argument('--cohort-graphs',action='store_true',help='Identical grouped MoE with cohort capture')
    p.add_argument('--spec-graphs',action='store_true',help='Compare eager speculation with target/head graphs')
    p.add_argument('--row-attention',action='store_true',help='Use existing attention per temporal row')
    p.add_argument('--long-baseline',type=Path,help='Frozen long-output corpus; speculative B2 only')
    p.add_argument('--speculation',action='store_true',help='B2 learned one-proposal native timing')
    args=p.parse_args()
    if args.spec_graphs and (not args.row_attention or not args.speculation):p.error('--spec-graphs requires --row-attention --speculation')
    if args.row_attention and not args.speculation:p.error('--row-attention requires --speculation')
    if args.long_baseline and (not args.speculation or args.queue_width!=2):p.error('--long-baseline requires B2 --speculation')
    if any(n<=0 for n in args.resident_pids):
        p.error('positive, explicitly admitted resident PIDs required')
    try:
        report=campaign(args.model,args.gpu,args.resident_pids,args.out.resolve(),args.queue_width,args.moe,args.cohort_graphs,args.speculation,args.long_baseline.resolve() if args.long_baseline else None,args.row_attention,args.spec_graphs)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        raise SystemExit('MMA throughput campaign invalid: '+str(exc)) from exc
    print(json.dumps({'completed':report['completed'],'performance_gate_passed':report['performance_gate_passed']}))


if __name__=='__main__':
    main()
