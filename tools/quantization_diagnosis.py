#!/usr/bin/env python3
"""CPU-only audit of frozen BF16 -> NVFP4 first-projection quantization."""
import argparse
import bisect
import hashlib
import json
import itertools
import math
from pathlib import Path
import struct
from projection_reference import FP4, SHAPE, exact, scale


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


SCALE_VALUES = tuple(scale(code) for code in range(127))


def nearest_scale(value):
    """Finite nonnegative E4M3, nearest with even-code ties, saturated."""
    if not math.isfinite(value) or value < 0:
        raise ValueError('Invalid scale input')
    values = SCALE_VALUES
    hi = bisect.bisect_left(values, value)
    if hi == 0: return 0
    if hi == len(values): return 126
    lo = hi - 1
    return min((lo, hi), key=lambda code: (abs(values[code]-value), code & 1))


def fp4_code(value):
    """Recorded kernel policy: midpoint ties away from zero, signed finite input."""
    if not math.isfinite(value): raise ValueError('Nonfinite FP4 input')
    return (8 if value < 0 else 0) | bisect.bisect_right((.25,.75,1.25,1.75,2.5,3.5,5), abs(value))


def audit(bf16, packed, scales, xbytes, alpha, shape=SHAPE):
    rows, cols = shape
    if (type(rows) is not int or type(cols) is not int or not 0 < rows <= SHAPE[0]
        or not 0 < cols <= SHAPE[1] or cols % 16):
        raise ValueError('Invalid matrix geometry')
    count = rows*cols
    if (len(bf16),len(packed),len(scales),len(xbytes)) != (count*2,count//2,count//16,cols*2):
        raise ValueError('Invalid operand size')
    bits = struct.unpack('<'+'H'*count,bf16)
    source = struct.unpack('<'+'f'*count,struct.pack('<'+'I'*count,*(v << 16 for v in bits)))
    x = struct.unpack('<'+'e'*cols,xbytes)
    if not all(math.isfinite(v) for v in itertools.chain(source,x)):
        raise ValueError('Nonfinite operands')
    expected_alpha = max(f32(max(abs(v) for v in source)/2688), f32(1e-12))
    if not math.isfinite(alpha) or alpha != expected_alpha:
        raise ValueError('Global scale differs from BF16 matrix amax policy')
    scale_mismatch=code_mismatch=ties=clipped=zeroed=0
    square_error=square_source=0.0
    maximum=0.0
    row_deltas=[]
    components=[]
    boundaries = [("query",3072),("relation",3456),("gate",6528),("sink",6552)] if shape==(6552,2304) else [("fixture",rows)]
    component_error=component_source=0.0
    component_deltas=[]
    component_start=0
    for row in range(rows):
        row_error=[]
        for start in range(row*cols,(row+1)*cols,16):
            values=source[start:start+16]
            raw=min(f32(max(abs(v) for v in values)/f32(6*alpha)),448.0)
            code=scales[start//16]
            factor=scale(code)
            scale_mismatch += code != nearest_scale(raw)
            effective=f32(factor*alpha)
            inverse=f32(1/effective) if effective>1e-30 else 0.0
            for i,value in enumerate(values):
                index=start+i;byte=packed[index//2]
                actual=(byte >> (4*(index%2))) & 15
                normalized=f32(value*inverse)
                code_mismatch += actual != fp4_code(normalized)
                ties += abs(normalized) in (.25,.75,1.25,1.75,2.5,3.5,5)
                clipped += abs(value)>6*effective
                zeroed += value != 0 and (actual & 7)==0
                represented=FP4[actual]*factor*alpha
                error=represented-value
                square_error += error*error;square_source += value*value
                component_error += error*error;component_source += value*value
                maximum=max(maximum,abs(error))
                row_error.append(error*x[index%cols])
        row_deltas.append(math.fsum(row_error))
        component_deltas.append(row_deltas[-1])
        name,end=boundaries[len(components)]
        if row+1==end:
            components.append(dict(name=name,rows=end-component_start,
                relative_l2_weight_error=math.sqrt(component_error/component_source) if component_source else None,
                first_token_delta_rms=math.sqrt(math.fsum(v*v for v in component_deltas)/len(component_deltas))))
            component_start=end;component_error=component_source=0.0;component_deltas=[]
    return dict(elements=count,blocks=count//16,global_scale=alpha,components=components,
                scale_policy_mismatches=scale_mismatch,fp4_policy_mismatches=code_mismatch,
                midpoint_ties=ties,values_above_represented_block_range=clipped,
                nonzero_source_quantized_to_zero=zeroed,max_abs_weight_error=maximum,
                rms_weight_error=math.sqrt(square_error/count),
                relative_l2_weight_error=math.sqrt(square_error/square_source) if square_source else None,
                first_token_delta_rms=math.sqrt(math.fsum(v*v for v in row_deltas)/rows),
                first_token_max_abs_delta=max(abs(v) for v in row_deltas))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    root=args.matrix
    paths={name:root/part for name,part in {
        'bf16':'state-2/projection-1.source.bin','packed':'state-0/projection-1.source.bin',
        'scales':'state-0/projection-1.scales.bin','x':'state-0/projection-1.x.f16',
        'bf16_x':'state-2/projection-1.x.f16','meta':'state-0/projection-1.json',
        'bf16_meta':'state-2/projection-1.json'}.items()}
    data={name:exact(path,size) for name,path,size in (
        (name,paths[name],size) for name,size in [('bf16',SHAPE[0]*SHAPE[1]*2),
        ('packed',SHAPE[0]*SHAPE[1]//2),('scales',SHAPE[0]*SHAPE[1]//16),
        ('x',SHAPE[1]*2),('bf16_x',SHAPE[1]*2)])}
    for name,kind in [('meta',2),('bf16_meta',0)]:
        size=paths[name].stat().st_size
        if not 0<size<=4096: raise ValueError('Invalid metadata size')
        data[name]=exact(paths[name],size)
        meta=json.loads(data[name])
        if any(type(meta.get(k)) is not int or meta[k]!=v for k,v in
               dict(rows=SHAPE[0],cols=SHAPE[1],position=0,visit=0,kind=kind).items()):
            raise ValueError('Invalid projection identity')
        if type(meta.get('alpha_bits')) is not int or not 0<=meta['alpha_bits']<=0xffffffff:
            raise ValueError('Invalid scale bits')
        if type(meta.get('batch')) is not int or not 1<=meta['batch']<=2048:
            raise ValueError('Invalid batch')
        if kind==0 and meta['alpha_bits']!=0x3f800000: raise ValueError('Invalid BF16 alpha')
        if name=='meta': alpha=struct.unpack('<f',struct.pack('<I',meta['alpha_bits']))[0]
    if data['x']!=data['bf16_x']: raise ValueError('Unaligned input controls')
    result=audit(data['bf16'],data['packed'],data['scales'],data['x'],alpha,shape=SHAPE)
    for name,path in paths.items():
        if exact(path,len(data[name]))!=data[name]: raise ValueError('Inputs changed during analysis')
    report=dict(kind='first-projection-quantization-audit',
                inputs={name:dict(bytes=len(data[name]),sha256=hashlib.sha256(data[name]).hexdigest())
                        for name,path in paths.items()},result=result)
    with args.output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
