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
from vision_handoff_reference import FEATURE_SHA, selected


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
    if (n.get('native_checks_passed') is not True or n.get('golden_checks') != 3 or n.get('spans') != [2047, 2061] or
        n.get('prompt_tokens') != 2065 or n.get('teacher_forced') != [40,12,309,17] or
        n.get('graphs') is not False or n.get('mtp') is not False or n.get('seed') != 42 or
        type(n.get('mode')) is not int or n['mode'] not in (0,2) or
        type(n.get('kv_format')) is not int or n['kv_format'] not in (0,1) or
        r.get('reference_revision') != pin['transformers_revision'] or
        r.get('checkpoint_revision') != pin['checkpoint_revision'] or
        r.get('completed') is not True or r.get('feature_sha256') != FEATURE_SHA or
        r.get('native_receipt_sha256') != digest(native/'native.json') or digest(features) != FEATURE_SHA):
        raise ValueError('incomplete/mismatched receipt or feature identity')
    raw = features.read_bytes()
    if len(raw) != 4*2304*2:
        raise ValueError('wrong feature length')
    spans = [2047, 2061]
    expected = {}
    for case in range(2):
        for pos in range(2069):
            if selected(pos):
                for stage in ['embedding', 'final_norm']:
                    expected[f'case-{case}-p{pos}-{stage}.f32'] = (stage, pos, case, 2304)
        for pos in range(2065, 2069):
            expected[f'case-{case}-p{pos}-logits.f32'] = ('logits', pos, case, 200058)
    if set(r['files']) != set(expected):
        raise ValueError('reference capture coverage mismatch')
    for directory in [native, reference]:
        if {f.name for f in directory.glob('*.f32')} != set(expected):
            raise ValueError('missing or extra capture rows')
    rows = []
    for name, (stage, pos, case, width) in expected.items():
        if digest(reference/name) != r['files'][name]:
            raise ValueError('reference capture changed')
        a, b = vector(native/name, width), vector(reference/name, width)
        if stage == 'embedding' and spans[case] <= pos < spans[case]+4:
            row = pos-spans[case]
            exact = [struct.unpack('<f', b'\0\0'+raw[i:i+2])[0]
                     for i in range(row*2304*2, (row+1)*2304*2, 2)]
            if a != exact or b != exact:
                raise ValueError('feature placement/normalization mismatch')
        mse = math.fsum((x-y)**2 for x, y in zip(a, b))/width
        ref_rms = math.sqrt(math.fsum(x*x for x in b)/width)
        item = dict(file=name, rmse=math.sqrt(mse), relative_rmse=math.sqrt(mse)/max(ref_rms,1e-30),
                    maximum_absolute=max(abs(x-y) for x, y in zip(a,b)))
        if stage == 'logits':
            item['native_top1'] = max(range(width), key=a.__getitem__)
            item['reference_top1'] = max(range(width), key=b.__getitem__)
        rows.append(item)
    return dict(structural_checks_passed=True, files=len(rows), rows=rows,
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
