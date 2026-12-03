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


def run_campaign(model, gpu, mode, out):
    out.mkdir(parents=True, exist_ok=False)
    # check=True is intentional: no preflight/inference can follow a failed build.
    target = '.build/batch2-exact-native' if mode == 'grouped-exact' else '.build/batch2-native'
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
        if any(line.split(',')[0].strip() == gpu for line in active.splitlines()):
            raise ValueError('selected GPU has active compute users')
        binary = ROOT / target
        source = ['src/engine/engine_forward_phases.h', 'test/batch2_native.c',
                  'test/batch2_activation.h', 'test/batch2_diagnostics.h']
        if mode == 'grouped-exact':
            source.append('test/batch2_exact_dense.cu')
        report = {'mode': mode, 'expected_group_level': MODES[mode], 'passed': False,
                  'binary_sha256': digest(binary), 'gpu_uuid': gpu,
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
                summary = (analyze_mma_profile if mode == 'mma-profile' else analyze)(records, report)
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
    args = p.parse_args()
    try:
        report = run_campaign(args.model, args.gpu, args.mode, args.out.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'B2 experiment refused/failed: {exc}') from exc
    print(json.dumps({'passed': report['passed'], 'exit_code': report['exit_code']}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
