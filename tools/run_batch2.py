#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Build and qualify one owned RTX B=2 experiment; never reuse a failed build.
No services, downloads, driver changes or automatic numerical acceptance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from qualify_batch2 import analyze, analyze_mma_profile

ROOT = Path(__file__).resolve().parents[1]
MODES = {'cohort-reference': 0, 'grouped-qkv': 1, 'grouped-dense': 2,
         'grouped-all': 3, 'grouped-controllers': 4, 'grouped-output': 5,
         'grouped-output-controllers': 6, 'grouped-exact': 7, 'mma-profile': 3}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_mode(records, expected):
    levels = {r.get('group_level') for r in records
              if r.get('kind') == 'pair' and r.get('variant') == 1}
    if levels != {expected}:
        raise ValueError(f'wrong/missing candidate group level: {sorted(levels, key=str)} != {expected}')


def gpu_admission(active, gpu, mode, shared_pids=(), free_mib=None):
    seen = {int(line.split(',')[1].strip()) for line in active.splitlines()
            if line.split(',')[0].strip() == gpu}
    if shared_pids:
        if mode != 'mma-profile':
            raise ValueError('shared admission is limited to MMA correctness/isolation, never performance')
        if any(type(pid) is not int or pid <= 0 for pid in shared_pids) or set(shared_pids) != seen:
            raise ValueError('shared GPU process snapshot changed or is invalid')
        if type(free_mib) is not int or free_mib < 32768:
            raise ValueError('shared correctness run requires at least 32 GiB free before loading')
    elif seen:
        raise ValueError('selected GPU has active compute users')
    return sorted(seen)


def run_campaign(model, gpu, mode, out, shared_pids=(), queue_width=None):
    if queue_width is not None and (queue_width not in (2,4,8) or mode != 'mma-profile'):
        raise ValueError('queue-width is a fixed-width MMA isolation mode only')
    out.mkdir(parents=True, exist_ok=False)
    # check=True is intentional: no preflight/inference can follow a failed build.
    target = (f'.build/batch-queue-{queue_width}' if queue_width else
              '.build/batch2-exact-native' if mode == 'grouped-exact' else '.build/batch2-native')
    with (out / 'build.log').open('x') as log:
        subprocess.run(['make', '-j8', 'CUDA_ARCH=120a', target], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', gpu):
        raise ValueError('explicit GPU UUID required')
    import fcntl  # This operator tool is Linux-only; importing validators remains portable.
    with open('/tmp/inference-hillclimb.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                          '--format=csv,noheader'], text=True)
        free_mib = None
        if shared_pids:
            free_mib = int(subprocess.check_output(
                ['nvidia-smi', '--id='+gpu, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
        admitted = gpu_admission(active, gpu, mode, shared_pids, free_mib)
        binary = ROOT / target
        source = ['src/engine/engine_forward_phases.h', 'test/batch2_native.c',
                  'test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h', 'test/batch2_diagnostics.h']
        if queue_width:
            source.append('test/batch2_token_clock.h')
        if mode == 'grouped-exact':
            source.append('test/batch2_exact_dense.cu')
        report = {'mode': mode, 'queue_width':queue_width, 'expected_group_level': MODES[mode], 'passed': False,
                  'binary_sha256': digest(binary), 'gpu_uuid': gpu,
                  'execution_scope': 'shared_correctness_only' if shared_pids else 'idle_gpu_experiment',
                  'admitted_peer_pids': admitted, 'free_mib_before': free_mib,
                  'throughput_qualification_eligible': not bool(shared_pids) and mode != 'mma-profile',
                  'source_sha256': {name: digest(ROOT / name) for name in source}}
        begin = time.monotonic()
        with (out / 'run.jsonl').open('x') as stdout, (out / 'run.stderr').open('x') as stderr:
            result = subprocess.run([str(binary), str(model), '--' + mode], cwd=ROOT,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                    stdout=stdout, stderr=stderr)
        report.update(exit_code=result.returncode, elapsed_seconds=time.monotonic() - begin)
        try:
            records = [json.loads(line) for line in (out / 'run.jsonl').read_text().splitlines() if line.startswith('{')]
            verify_mode(records, MODES[mode])
            report['configuration_valid'] = True
            if not result.returncode:
                summary = (analyze_mma_profile(records, report, queue_width=queue_width)
                           if mode == 'mma-profile' else analyze(records, report))
                summary['execution_scope'] = report['execution_scope']
                summary['throughput_qualification_eligible'] = report['throughput_qualification_eligible']
                (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
                report['passed'] = True
        except (ValueError, KeyError, TypeError) as exc:
            report['validation_error'] = str(exc)
            if not report['exit_code']:
                report['exit_code'] = 1
        report['raw_sha256'] = digest(out / 'run.jsonl')
        (out / 'run-report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--queue-width',type=int,choices=[2,4,8])
    p.add_argument('--shared-with-pids', type=int, nargs='+', default=[],
                   help='Explicitly admit these existing PIDs for mma-profile correctness ONLY; >=32 GiB free')
    args = p.parse_args()
    try:
        report = run_campaign(args.model, args.gpu, args.mode, args.out.resolve(), args.shared_with_pids, args.queue_width)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'B2 experiment refused/failed: {exc}') from exc
    print(json.dumps({'passed': report['passed'], 'exit_code': report['exit_code']}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
