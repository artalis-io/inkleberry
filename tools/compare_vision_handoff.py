#!/usr/bin/env python3
"""Report pinned-reference handoff errors without inventing numerical tolerances.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import json
import math
from pathlib import Path
import struct
from vision_reference import digest, ROOT
from vision_handoff_reference import FEATURE_SHA, selected, native_layout


def vector(path, width):
    data = path.read_bytes()
    if len(data) != width*4:
        raise ValueError('incorrect vector length: '+str(path))
    out = list(struct.unpack('<'+'f'*width, data))
    if not all(math.isfinite(x) for x in out):
        raise ValueError('nonfinite vector: '+str(path))
    return out


def compare(native, reference, features):
    n = json.loads((native/'native.json').read_text())
    r = json.loads((reference/'reference.json').read_text())
    pin = json.loads((ROOT/'docs/design/vision-reference.json').read_text())
    cases, stages = native_layout(n)
    if (r.get('reference_revision') != pin['transformers_revision'] or
        r.get('checkpoint_revision') != pin['checkpoint_revision'] or
        r.get('completed') is not True or r.get('feature_sha256') != FEATURE_SHA or
        r.get('native_receipt_sha256') != digest(native/'native.json') or digest(features) != FEATURE_SHA):
        raise ValueError('incomplete/mismatched receipt or feature identity')
    raw = features.read_bytes()
    if len(raw) != 4*2304*2:
        raise ValueError('wrong feature length')
    spans = [2047, 2061]
    expected = {}
    for case, span in cases:
        for pos in range(2069):
            if selected(pos):
                for stage, width in stages.items():
                    expected[f'case-{case}-p{pos}-{stage}.f32'] = (stage, pos, case, width)
        for pos in range(2065, 2069):
            expected[f'case-{case}-p{pos}-logits.f32'] = ('logits', pos, case, 200058)
    if set(r['files']) != set(expected):
        raise ValueError('reference capture coverage mismatch')
    for directory in [native, reference]:
        extras = {f'projection-{case}.y.f32' for case, _ in cases} if directory == native and len(cases)==3 else set()
        if {f.name for f in directory.glob('*.f32')} != set(expected) | extras:
            raise ValueError('missing or extra capture rows')
    rows = []
    for name, (stage, pos, case, width) in expected.items():
        if digest(reference/name) != r['files'][name]:
            raise ValueError('reference capture changed')
        a, b = vector(native/name, width), vector(reference/name, width)
        if stage == 'embedding' and case < 2 and spans[case] <= pos < spans[case]+4:
            row = pos-spans[case]
            exact = b''.join(b'\0\0'+raw[i:i+2]
                             for i in range(row*2304*2, (row+1)*2304*2, 2))
            if (native/name).read_bytes() != exact or (reference/name).read_bytes() != exact:
                raise ValueError('feature placement/normalization mismatch')
        mse = math.fsum((x-y)**2 for x, y in zip(a, b))/width
        ref_rms = math.sqrt(math.fsum(x*x for x in b)/width)
        item = dict(file=name, rmse=math.sqrt(mse), relative_rmse=math.sqrt(mse)/max(ref_rms,1e-30),
                    maximum_absolute=max(abs(x-y) for x, y in zip(a,b)))
        if stage == 'logits':
            item['native_top1'] = max(range(width), key=a.__getitem__)
            item['reference_top1'] = max(range(width), key=b.__getitem__)
            for label, values in [('native', a), ('reference', b)]:
                top = sorted(range(width), key=values.__getitem__, reverse=True)[:2]
                item[label+'_top1_margin'] = values[top[0]]-values[top[1]]
        rows.append(item)
    prefix_controls = []
    for backend, directory in [('native', native), ('reference', reference)]:
        for position in [0, 2046]:
            name0 = f'case-0-p{position}-final_norm.f32'
            name1 = f'case-1-p{position}-final_norm.f32'
            a, b = vector(directory/name0, 2304), vector(directory/name1, 2304)
            prefix_controls.append(dict(backend=backend, position=position,
                bit_identical=(directory/name0).read_bytes() == (directory/name1).read_bytes(),
                rmse=math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/2304),
                maximum_absolute=max(abs(x-y) for x,y in zip(a,b))))
    text_control = []
    if len(cases) == 3:
        for stage in [*stages, 'logits']:
            text = [r for r in rows if r['file'].startswith('case-2-') and r['file'].endswith('-'+stage+'.f32')]
            images = [r for r in rows if not r['file'].startswith('case-2-') and r['file'].endswith('-'+stage+'.f32')]
            text_control.append(dict(stage=stage, text_max_relative_rmse=max(r['relative_rmse'] for r in text),
                                     image_max_relative_rmse=max(r['relative_rmse'] for r in images)))
    return dict(structural_checks_passed=True, files=len(rows), rows=rows,
                prefix_controls=prefix_controls, text_control=text_control,
                qualification='PENDING NUMERICAL REVIEW; not a V1 promotion',
                native_profile=dict(mode=n['mode'], kv_format=n['kv_format']),
                reference_representation=r['representation'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = compare(a.native, a.reference, a.features)
    with a.output.open('x') as f:
        json.dump(report, f, indent=2);f.write('\n')


if __name__ == '__main__':
    main()
