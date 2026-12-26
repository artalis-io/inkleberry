#!/usr/bin/env python3
"""Compare offline S-V0 and standalone S-V1 FP32 captures. No GPU access."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import json
from pathlib import Path

import small_vision_reference as sv
from small_vision_reference import digest, require

POLICY = json.loads((sv.ROOT / 'test/fixtures/vision-encoder-fp32-policy.json').read_text())
INDICES = (0, 1, 2, 3, 4, 5, POLICY['public_logo_case'])


def weight_hashes(path):
    with path.open('rb') as f:
        raw = f.read(56312)
        require(sv.sha(raw) == sv.HEADER, 'wrong header')
        hashes = {}
        for name, spec in json.loads(raw[8:]).items():
            if name.startswith(sv.PREFIX):
                start, end = spec['data_offsets']
                f.seek(len(raw) + start)
                hashes[name] = sv.sha(f.read(end - start))
        return hashes


def check_capture(case, cells, input_hash):
    require(case['tokens'] == cells and case['positions'] == 4*cells + 1 and
            case['input_sha256'] == input_hash and len(case['captures']) == 28 and
            case['feature_sha256'] == case['captures'][27] and
            len(case['elapsed_ns']) == 5 and all(type(t) is int and t > 0
                                                 for t in case['elapsed_ns']) and
            all(case[key] is True for key in ('canonical_exact', 'repeat_exact',
                                               'cancel_recovery', 'shape_recovery')),
            'incomplete native lifecycle')


def checked_file(path, size, expected):
    require(path.stat().st_size == size and digest(path) == expected, str(path))


def metrics(cpu, gpu, shape):
    import numpy as np

    def load(path):
        data = np.fromfile(path, dtype='<f4').reshape(shape).astype(np.float64)
        require(np.isfinite(data).all(), 'nonfinite: ' + str(path))
        return data

    x, y = load(cpu), load(gpu)
    xx, yy = (x*x).sum(axis=1), (y*y).sum(axis=1)
    require((xx > 0).all() and (yy > 0).all(), 'zero row')
    return dict(worst_row_relative_rmse=float(np.sqrt(((x-y)**2).sum(axis=1)/xx).max()),
                minimum_row_cosine=float(((x*y).sum(axis=1)/np.sqrt(xx*yy)).min()))


def screen(final):
    return (final['worst_row_relative_rmse'] <= POLICY['composed_feature_relative_rmse_max']
            and final['minimum_row_cosine'] >= POLICY['composed_feature_cosine_min'])


def compare(args):
    cpu, native = args.reference, args.native
    reference = json.loads((cpu / 'receipt.json').read_text())
    run = json.loads((native / 'native.json').read_text())
    pins, _, _, _ = sv.inventory(args.checkpoint, args.model_program, None)
    pins.pop('model_program_sha256')  # The CPU export may use a different build.
    pins.update(format_version=1, profile='small-vision-cpu-fp32-eager-v1',
                status='CPU reference only', exporter_sha256=digest(Path(sv.__file__)),
                environment=sv.PIXELS['environment'], transformers=sv.VISION['transformers_revision'])
    require(all(reference[k] == v for k, v in pins.items()), 'CPU reference pins')
    require(run['format_version'] == 1 and run['profile'] == 'small-vision-native-fp32-v1'
            and run['mode'] == 'complete-encoder' and run['tile'] == 64 and run['cleanup'] is True
            and run['weight_sha256'] == weight_hashes(args.checkpoint / sv.SHARD),
            'native profile or weights')
    cases = {case['name']: case for case in reference['cases']}
    require(len(cases) == len(reference['cases']) == len(INDICES) and
            tuple(c['index'] for c in run['cases']) == INDICES, 'case coverage')
    report = dict(format_version=1, revision=pins['revision'], profile=run['profile'],
                  cpu_sha256=digest(cpu / 'receipt.json'), native_sha256=digest(native / 'native.json'),
                  screen_profile=POLICY['profile'], cases={}, failures=[])
    frozen = {c['case']: c for c in sv.PIXELS['cases']}
    for result in run['cases']:
        i = result['index']
        w, h, c = POLICY['cases'][i]
        name = 'logo' if i == POLICY['public_logo_case'] else f'{w}x{h}-c{c}'
        ref = cases[name]
        rows, cols = (h + 39)//40, (w + 39)//40
        cells = rows * cols
        require(ref['grid'] == [[1, rows, cols]] and ref['repeat_bit_exact'] is True
                and len(ref['files']) == 28, name)
        if name != 'logo':
            require(all(ref[k] == frozen[name][k] for k in
                        ('input_sha256', 'fp32_sha256', 'bf16_sha256')), name)
        checked_file(cpu / (name + '.pixels'), (w*c + 7)*h - 7, ref['input_sha256'])
        checked_file(cpu / (name + '.canonical.f32'), cells*4800*4, ref['fp32_sha256'])
        check_capture(result, cells, ref['input_sha256'])
        stages = []
        for j, capture in enumerate(result['captures']):
            shape = sv.stage_shape(j, cells)
            size = shape[0]*shape[1]*4
            a = cpu / f'{name}-stage-{j:02}.f32'
            b = native / f'case-{i:02}-stage-{j:02}.f32'
            checked_file(a, size, ref['files'][a.name])
            checked_file(b, size, capture)
            stages.append(metrics(a, b, shape))
        report['cases'][name] = stages
        if not screen(stages[-1]):
            report['failures'].append(name)
        print(name, stages[-1])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'model-program', 'reference', 'native', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    report = compare(args)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    if report['failures']:
        raise SystemExit('Final feature diagnostic failed: ' + ', '.join(report['failures']))
