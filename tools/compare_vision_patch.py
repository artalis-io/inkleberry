#!/usr/bin/env python3
"""Strict first-stage vision qualification; Python standard library only.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from vision_patch_reference import CASES

ROOT = Path(__file__).resolve().parents[1]


def bf16(raw):
    if len(raw) % 2:
        raise ValueError('odd BF16 payload')
    values = [struct.unpack('<f', struct.pack('<I', x[0] << 16))[0] for x in struct.iter_unpack('<H', raw)]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('nonfinite capture')
    return values


def compare(native, reference, matched=False):
    policy = json.loads((ROOT / 'test/fixtures/vision-patch-policy.json').read_text())
    n = json.loads((native / 'native.json').read_text())
    r = json.loads((reference / 'reference.json').read_text())
    if n.get('format_version') != 1 or n.get('cases') != 8 or n.get('snapshots') != 32 or any(n.get(k) is not True for k in ['repeat_exact', 'cancel_recovery', 'cleanup']):
        raise ValueError('incomplete native receipt')
    if r.get('format_version') != 1 or r.get('cases') != 8 or r.get('dtype') != 'BF16' or r.get('device') != 'CPU':
        raise ValueError('incomplete pinned CPU reference')
    mode = 'matched-operator-inputs' if matched else 'end-to-end'
    if r.get('mode', 'end-to-end') != mode:
        raise ValueError('operator replay cannot substitute for end-to-end qualification')
    if matched:
        operands = {f'{w}x{h}-c{c}.{stage}.bf16' for w,h,c in CASES for stage in ['projected','embeddings']}
        if set(r.get('operand_sha256', {})) != operands:
            raise ValueError('incomplete same-input operand identity')
        for name in operands:
            if hashlib.sha256((native/name).read_bytes()).hexdigest() != r['operand_sha256'][name]:
                raise ValueError('same-input operand identity mismatch')
    if n.get('weight_sha256') != r.get('weight_sha256') or len(n['weight_sha256']) != 6:
        raise ValueError('weight identity mismatch')
    expected = set()
    results = []
    for w, h, c in CASES:
        tag = f'{w}x{h}-c{c}'; tokens = ((w+39)//40)*((h+39)//40)
        for stage, count in [('packed', tokens*4800), ('projected', tokens*4*1024), ('embeddings', (tokens*4+1)*1024), ('normalized', (tokens*4+1)*1024)]:
            name = f'{tag}.{stage}.bf16'; expected.add(name)
            a = (native/name).read_bytes(); b = (reference/name).read_bytes()
            if hashlib.sha256(b).hexdigest() != r['files'][name] or len(a) != 2*count or len(b) != 2*count:
                raise ValueError('missing/tampered/wrong-shape capture')
            x, y = bf16(a), bf16(b)
            if stage == 'embeddings' and a[:2048] != b[:2048]:
                raise ValueError('class token addition mismatch')
            if stage == 'packed' and a != b:
                raise ValueError('patch ordering/casting mismatch')
            diff = [u-v for u,v in zip(x,y)]
            error2 = math.fsum(d*d for d in diff)
            xx = math.fsum(u*u for u in x); yy = math.fsum(v*v for v in y)
            relative = math.sqrt(error2 / max(yy, 1e-30))
            cosine = math.fsum(u*v for u,v in zip(x,y)) / math.sqrt(max(xx*yy, 1e-60))
            if relative > policy['relative_rmse_max'] or cosine < policy['cosine_min']:
                raise ValueError('predeclared operator error budget exceeded: '+name)
            for u, v, d in zip(x,y,diff):
                magnitude = max(abs(u), abs(v))
                ulp = 2.0 ** (max(math.frexp(magnitude)[1]-1, -126) - 7)
                if abs(d) > policy['bf16_ulps_max'] * ulp + policy['absolute_floor']:
                    raise ValueError('predeclared BF16 element error budget exceeded: '+name)
            bound_violations = 0
            if stage == 'projected':
                arrays = []
                for kind in ['dot-f64','abs-dot-f64']:
                    fname = f'{tag}.{kind}.f64'; raw=(reference/fname).read_bytes()
                    if len(raw) != count*8 or hashlib.sha256(raw).hexdigest() != r['files'][fname]:
                        raise ValueError('invalid independent dot reference')
                    vals = [t[0] for t in struct.iter_unpack('<d', raw)]
                    if not all(math.isfinite(v) for v in vals): raise ValueError('nonfinite dot reference')
                    arrays.append(vals)
                gamma = (1200*2**-24)/(1-1200*2**-24)
                for value, exact, abs_sum in zip(x,*arrays):
                    if abs(value-exact) > gamma*abs_sum + abs(exact)/256 + 1e-6:
                        bound_violations += 1
                if bound_violations: raise ValueError('independent FP32 accumulation bound exceeded')
            results.append(dict(file=name, relative_rmse=relative, cosine=cosine, max_abs=max(map(abs,diff)), bound_violations=bound_violations))
    if {p.name for p in native.glob('*.bf16')} != expected:
        raise ValueError('missing/extra native captures')
    return dict(passed=True, mode=mode, end_to_end_qualified=not matched, snapshots=32, cases=8, policy=policy, results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--matched-operator-inputs',action='store_true')
    a=p.parse_args()
    result=compare(a.native,a.reference,a.matched_operator_inputs)
    with a.output.open('x') as out: json.dump(result,out,indent=2);out.write('\n')
    print('Vision first-stage qualification: 32/32 captures passed')


if __name__=='__main__': main()
