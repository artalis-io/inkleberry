#!/usr/bin/env python3
"""Independent first-stage composition check; no CUDA execution or runtime import.

This is a numerical engineering bound under documented IEEE/build assumptions,
not a formal proof or automatic approval of vision serving.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from compare_vision_patch import bf16, compare
from vision_patch_reference import CASES

ROOT = Path(__file__).resolve().parents[1]
U32 = 2.0**-24
U64 = 2.0**-53
TINY32 = 2.0**-149


def gamma(n, unit):
    if n < 0 or n * unit >= 1:
        raise ValueError('invalid reduction bound')
    return math.nextafter(n * unit / (1 - n * unit), math.inf) if n else 0.0


def f32(value):
    try:
        result = struct.unpack('<f', struct.pack('<f', value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError('FP32 overflow outside this contract') from error
    if not math.isfinite(result):
        raise ValueError('nonfinite arithmetic')
    return result


def round_bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', f32(value)))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    result = struct.unpack('<f', struct.pack('<I', (rounded & 0xffff) << 16))[0]
    if not math.isfinite(result):
        raise ValueError('BF16 overflow outside this contract')
    return result


def rounded_interval(low, high):
    """Outward binary64 endpoints, followed by monotone FP32 rounding."""
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError('invalid arithmetic interval')
    return f32(math.nextafter(low, -math.inf)), f32(math.nextafter(high, math.inf))


def multiply(a, b):
    values = [x*y for x in a for y in b]
    return rounded_interval(min(values), max(values))


def norm_bounds(row, weight, bias, depth=12, epsilon=1e-5):
    """Bound the two-pass FP32 norm from independent sums/intervals.

    Four serial additions + eight binary reduction levels give depth <=12.
    No CUDA lane/tree implementation is replayed. gamma_N(binary64) also
    encloses the independent host sums; gradual-underflow terms are explicit.
    """
    if len(row) != 1024 or len(weight) != 1024 or len(bias) != 1024:
        raise ValueError('wrong norm geometry')
    if not all(math.isfinite(x) for x in [*row, *weight, *bias]):
        raise ValueError('nonfinite norm operand')
    n = len(row)
    reduction = gamma(depth, U32)
    host = gamma(n, U64)
    mean = math.fsum(row) / n
    magnitude = math.fsum(abs(x) for x in row) / n
    coefficient = math.nextafter(reduction + host, math.inf)
    mean_error = math.nextafter(math.nextafter(coefficient * magnitude, math.inf) + n*TINY32, math.inf)
    # The mean division by 1024 is exact for normal inputs. An extra rounded
    # interval covers underflow and conservatively encloses independent rounding.
    mu = rounded_interval(mean-mean_error, mean+mean_error)
    centered = [rounded_interval(x-mu[1], x-mu[0]) for x in row]
    squares = []
    for lo, hi in centered:
        lower = 0.0 if lo <= 0 <= hi else min(lo*lo, hi*hi)
        upper = max(lo*lo, hi*hi)
        q = rounded_interval(lower, upper)
        squares.append((max(0.0, q[0]), q[1]))
    lower_sum = math.fsum(x[0] for x in squares)
    upper_sum = math.fsum(x[1] for x in squares)
    sum_error = math.nextafter(math.nextafter(coefficient*upper_sum, math.inf) + n*TINY32, math.inf)
    variance = rounded_interval(max(0.0, lower_sum-sum_error)/n, (upper_sum+sum_error)/n)
    eps = f32(epsilon)  # CUDA's FP32 literal, not a silently substituted FP64 value.
    denominator = rounded_interval(max(0.0, variance[0])+eps, variance[1]+eps)
    if denominator[0] <= 0:
        raise ValueError('nonpositive norm denominator')
    # Precise CUDA sqrt/divide, with outward binary64 endpoints before FP32 casts.
    root = rounded_interval(math.sqrt(denominator[0]), math.sqrt(denominator[1]))
    inverse = rounded_interval(1.0/root[1], 1.0/root[0])
    bounds = []
    for d, w, b in zip(centered, weight, bias):
        scaled = multiply(multiply(d, inverse), (w, w))
        affine = rounded_interval(scaled[0]+b, scaled[1]+b)
        bounds.append((round_bf16(affine[0]), round_bf16(affine[1])))
    return bounds


def read_verified(directory, receipt, name, count):
    raw = (directory/name).read_bytes()
    if len(raw) != count*2 or hashlib.sha256(raw).hexdigest() != receipt['files'].get(name):
        raise ValueError('missing/tampered composition operand: '+name)
    return raw, bf16(raw)


def qualify(native, reference, operators):
    contract = json.loads((ROOT/'test/fixtures/vision-composed-contract.json').read_text())
    if contract['kernel_sha256'] != hashlib.sha256((ROOT/'cuda/vision_patch.cu').read_bytes()).hexdigest():
        raise ValueError('kernel changed; derive/review the contract again')
    if (contract['row_width'], contract['reduction_depth'], contract['epsilon']) != (1024, 12, 1e-5):
        raise ValueError('unsupported composition contract')
    # Mandatory independent operator checks retain every original threshold.
    paired = compare(native, operators, matched=True)
    original = json.loads((reference/'reference.json').read_text())
    actual = json.loads((native/'native.json').read_text())
    if original.get('format_version') != 1 or original.get('cases') != 8 or original.get('dtype') != 'BF16' or original.get('device') != 'CPU':
        raise ValueError('incomplete original CPU reference')
    if contract.get('format_version') != 1:
        raise ValueError('unsupported composition contract version')
    if original.get('mode', 'end-to-end') != 'end-to-end' or original.get('composition') != dict(format_version=1, identity=contract['identity']):
        raise ValueError('an original composition reference is required')
    if actual['weight_sha256'] != original.get('weight_sha256'):
        raise ValueError('composition weight identity mismatch')
    norm_w_raw, norm_w = read_verified(reference, original, 'norm-weight.bf16', 1024)
    norm_b_raw, norm_b = read_verified(reference, original, 'norm-bias.bf16', 1024)
    for raw, expected in zip([norm_w_raw, norm_b_raw], actual['weight_sha256'][4:]):
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('norm weights do not match native weights')
    policy = json.loads((ROOT/'test/fixtures/vision-patch-policy.json').read_text())
    results = []
    for w,h,c in CASES:
        tag=f'{w}x{h}-c{c}'; tokens=((w+39)//40)*((h+39)//40); patches=tokens*4
        captures = {}
        for stage, count in [('packed', tokens*4800), ('projected', patches*1024), ('embeddings', (patches+1)*1024), ('normalized', (patches+1)*1024)]:
            name=f'{tag}.{stage}.bf16'
            raw, baseline=read_verified(reference, original, name, count)
            observed_raw=(native/name).read_bytes()
            observed=bf16(observed_raw)
            if len(observed) != count:
                raise ValueError('wrong native shape')
            if stage == 'packed' and raw != observed_raw:
                raise ValueError('composed packing mismatch')
            error2=math.fsum((x-y)**2 for x,y in zip(observed,baseline))
            xx=math.fsum(x*x for x in observed); yy=math.fsum(y*y for y in baseline)
            relative=math.sqrt(error2/max(yy,1e-30))
            cosine=math.fsum(x*y for x,y in zip(observed,baseline))/math.sqrt(max(xx*yy,1e-60))
            if relative > policy['relative_rmse_max'] or cosine < policy['cosine_min']:
                raise ValueError('original aggregate budget exceeded: '+name)
            captures[stage]=observed
        _, positions=read_verified(reference, original, f'{tag}.positions.bf16', patches*1024)
        projected=captures['projected']; embedded=captures['embeddings']; normalized=captures['normalized']
        expected_patch=[round_bf16(f32(x+p)) for x,p in zip(projected,positions)]
        expected_raw=b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',x))[0]>>16) for x in expected_patch)
        native_raw=(native/f'{tag}.embeddings.bf16').read_bytes()
        original_class=(reference/f'{tag}.embeddings.bf16').read_bytes()[:2048]
        if native_raw[:2048] != original_class or native_raw[2048:] != expected_raw:
            raise ValueError('composed position/class arithmetic mismatch: '+tag)
        widest = 0.0
        for row in range(patches+1):
            start=row*1024
            limits=norm_bounds(embedded[start:start+1024],norm_w,norm_b)
            for value,(lo,hi) in zip(normalized[start:start+1024],limits):
                if not lo <= value <= hi:
                    raise ValueError('derived normalization bound exceeded: '+tag)
                widest=max(widest,hi-lo)
        results.append(dict(case=tag,rows=patches+1,position_exact=True,norm_bound_violations=0,max_norm_enclosure_width=widest))
    # Preserve the old verdict; only the known pointwise rounding rejection can
    # coexist with this new candidate contract. Structural/other errors stay fatal.
    try:
        compare(native,reference)
        legacy=dict(passed=True)
    except ValueError as error:
        if not str(error).startswith('predeclared BF16 element error budget exceeded:'):
            raise
        legacy=dict(passed=False,error=str(error))
    return dict(format_version=1,contract=contract,contract_passed=True,
                qualification_scope='compositional-first-stage',promotion='requires-review',
                vision_encoder_qualified=False,legacy_comparison=legacy,
                paired_operator_checks=paired['snapshots'],results=results,
                native_receipt_sha256=hashlib.sha256((native/'native.json').read_bytes()).hexdigest(),
                reference_receipt_sha256=hashlib.sha256((reference/'reference.json').read_bytes()).hexdigest(),
                operator_receipt_sha256=hashlib.sha256((operators/'reference.json').read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['native','reference','operators','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=qualify(args.native,args.reference,args.operators)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2);out.write('\n')
    print('Compositional first-stage contract passed; promotion requires review')


if __name__=='__main__': main()
