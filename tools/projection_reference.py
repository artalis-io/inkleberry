#!/usr/bin/env python3
"""Independent format decoding and FP64 dot products over captured prepared operands."""
import json
import math
from pathlib import Path
import struct

SHAPE = (6552,2304)
FP4 = (0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0)


def scale(code):
    if type(code) is not int or not 0 <= code < 127:
        raise ValueError('Invalid nonnegative finite E4M3 scale')
    exponent,mantissa = code >> 3,code & 7
    return math.ldexp(mantissa,-9) if not exponent else math.ldexp(8+mantissa,exponent-10)


def nvfp4_row(packed,scales):
    if len(packed)*2 != len(scales)*16:
        raise ValueError('Invalid NVFP4 block geometry')
    result = bytearray()
    for block,code in enumerate(scales):
        factor = scale(code);values = []
        for byte in packed[block*8:(block+1)*8]:
            values.extend((FP4[byte & 15]*factor,FP4[byte >> 4]*factor))
        result.extend(struct.pack('<16e',*values))
    return bytes(result)


def bf16_row(source):
    if len(source)%2: raise ValueError('Invalid BF16 bytes')
    n = len(source)//2
    bits = struct.unpack('<'+'H'*n,source)
    values = struct.unpack('<'+'f'*n,struct.pack('<'+'I'*n,*(v << 16 for v in bits)))
    if not all(math.isfinite(v) for v in values): raise ValueError('Nonfinite BF16 source')
    try: return struct.pack('<'+'e'*n,*values)
    except (OverflowError,struct.error) as e: raise ValueError('BF16 source outside finite FP16 domain') from e


def exact(path,size):
    with path.open('rb') as f: data = f.read(size+1)
    if len(data) != size: raise ValueError('Invalid operand size: '+path.name)
    return data


def residual(actual,reference,bounds):
    if not actual or len(actual)!=len(reference) or len(actual)!=len(bounds):
        raise ValueError('Unaligned reference vectors')
    if any(not math.isfinite(v) for values in (actual,reference,bounds) for v in values) or any(b<0 for b in bounds):
        raise ValueError('Invalid reference values')
    errors = [abs(a-b) for a,b in zip(actual,reference)]
    worst = max(range(len(errors)),key=errors.__getitem__)
    norm = math.fsum(v*v for v in reference)
    ratios=[e/b for e,b in zip(errors,bounds) if b]
    return dict(max_abs=errors[worst],worst_row=worst,rms=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                relative_l2=math.sqrt(math.fsum(e*e for e in errors)/norm) if norm else None,
                bound_violations=sum(e>b for e,b in zip(errors,bounds)),
                max_bound_ratio=None if any(e and not b for e,b in zip(errors,bounds)) else max(ratios,default=0))


def analyse(directory,run=1,shape=SHAPE):
    directory = Path(directory);prefix = directory/f'projection-{run}'
    meta = json.loads(prefix.with_suffix('.json').read_text())
    rows,cols = shape
    if (type(rows) is not int or type(cols) is not int or not 0<rows<=SHAPE[0] or not 0<cols<=SHAPE[1] or cols%16 or
        any(type(meta.get(k)) is not int for k in ['rows','cols','batch','position','visit','kind','alpha_bits']) or
        (meta['rows'],meta['cols'])!=shape or not 1<=meta['batch']<=2048 or meta['position']!=0 or meta['visit']!=0 or meta['kind'] not in (0,2) or not 0<=meta['alpha_bits']<=0xffffffff):
        raise ValueError('Invalid projection identity')
    alpha = struct.unpack('<f',struct.pack('<I',meta['alpha_bits']))[0]
    if not math.isfinite(alpha) or alpha < 2**-78 or (meta['kind']==0 and alpha!=1):
        raise ValueError('Invalid effective cuBLAS alpha')
    def read(name,size): return exact(Path(str(prefix)+'.'+name),size)
    xbytes = read('x.f16',cols*2)
    x = struct.unpack('<'+'e'*cols,xbytes)
    y = struct.unpack('<'+'f'*rows,read('y.f32',rows*4))
    if not all(math.isfinite(v) for v in (*x,*y)): raise ValueError('Nonfinite input/output')
    weights = read('weights.f16',rows*cols*2)
    source = read('source.bin',rows*cols*2 if meta['kind']==0 else rows*cols//2)
    scales = read('scales.bin',rows*cols//16) if meta['kind']==2 else None
    refs=[];bounds=[]
    # FP16 products are exactly representable in FP32. Allow K+2 FP32 rounding
    # steps and the much smaller FP64 reference accumulation/product bound.
    n=cols+2;u32=2**-24;u64=2**-53
    gamma=n*u32/(1-n*u32)+n*u64/(1-n*u64)
    for row in range(rows):
        represented = weights[row*cols*2:(row+1)*cols*2]
        if scales is None:
            decoded = bf16_row(source[row*cols*2:(row+1)*cols*2])
        else:
            decoded = nvfp4_row(source[row*cols//2:(row+1)*cols//2],scales[row*cols//16:(row+1)*cols//16])
        if decoded != represented:
            raise ValueError('Device preparation differs from independent decode at row '+str(row))
        w=struct.unpack('<'+'e'*cols,represented)
        if not all(math.isfinite(v) for v in w): raise ValueError('Nonfinite prepared weight')
        products=[a*b for a,b in zip(w,x)]
        refs.append(math.fsum(products)*alpha)
        bounds.append(math.fsum(abs(v) for v in products)*alpha*gamma)
    return dict(meta=meta,prepared_elements_verified=rows*cols,arithmetic=residual(y,refs,bounds),
                reference=refs,observed=list(y),bounds=bounds)


def decomposition(left,right):
    a,b=left['observed'],right['observed'];x,y=left['reference'],right['reference']
    if not a or len({len(a),len(b),len(x),len(y)})!=1: raise ValueError('Unaligned profile outputs')
    actual=[u-v for u,v in zip(a,b)];represented=[u-v for u,v in zip(x,y)]
    rest=[u-v for u,v in zip(actual,represented)]
    norm=math.fsum(v*v for v in actual)
    return dict(observed_delta_rms=math.sqrt(norm/len(actual)),
                represented_delta_rms=math.sqrt(math.fsum(v*v for v in represented)/len(actual)),
                arithmetic_delta_rms=math.sqrt(math.fsum(v*v for v in rest)/len(actual)),
                arithmetic_delta_relative_l2=math.sqrt(math.fsum(v*v for v in rest)/norm) if norm else None)


def controls(rows):
    if len(rows)!=4: raise ValueError('Four projection profiles required')
    x=[r['hashes']['projection-1.x.f16'] for r in rows]
    if len(set(x))!=1: raise ValueError('Profile inputs differ; cannot attribute delta to weights')
    for left,right in [(0,1),(2,3)]:
        names=['projection-1.'+s for s in ['json','source.bin','weights.f16','y.f32']]
        if left==0: names.append('projection-1.scales.bin')
        if any(rows[left]['hashes'][n]!=rows[right]['hashes'][n] for n in names):
            raise ValueError('Initial projection unexpectedly depends on KV precision')
    return dict(common_fp16_input_sha256=x[0],fixed_weight_kv_controls_byte_identical=True)
