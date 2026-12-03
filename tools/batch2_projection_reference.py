#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Independent FP64 dot products for identical-input B1/B2 NVFP4 captures.
This measures represented-weight arithmetic, not original-model quantization loss.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from projection_reference import exact, nvfp4_row
from batch2_rounding import row as singleton_row

NAMES = {'qrgs', 'key', 'value', 'output'}


def metrics(actual, reference):
    errors = [abs(a - b) for a, b in zip(actual, reference)]
    norm = math.fsum(x*x for x in reference)
    return {'max_abs': max(errors), 'rmse': math.sqrt(math.fsum(x*x for x in errors)/len(errors)),
            'relative_l2': math.sqrt(math.fsum(x*x for x in errors)/norm) if norm else None}


def analyze(root, name):
    if name not in NAMES:
        raise ValueError('unknown operator')
    root = Path(root)
    prefix = 'projection-' + name
    with (root/(prefix+'.json')).open('rb') as f:
        metadata = f.read(4097)
    if len(metadata) > 4096:
        raise ValueError('oversized capture metadata')
    meta = json.loads(metadata)
    if not isinstance(meta, dict):
        raise ValueError('capture metadata must be an object')
    rows, cols = meta.get('rows'), meta.get('cols')
    if (any(type(meta.get(k)) is not int for k in ['rows', 'cols', 'batch', 'visit', 'kind', 'alpha_bits']) or
            not 0 < rows <= 6552 or not 0 < cols <= 9216 or cols % 16 or
            meta['batch'] != 2 or meta['visit'] != 0 or meta['kind'] != 2 or
            not 0 <= meta['alpha_bits'] <= 0xffffffff):
        raise ValueError('invalid capture geometry/identity')
    alpha = struct.unpack('<f', struct.pack('<I', meta['alpha_bits']))[0]
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('invalid global scale')
    hashes = {prefix+'.json': hashlib.sha256(metadata).hexdigest()}
    def read(suffix, size):
        filename = prefix + suffix
        data = exact(root/filename, size)
        hashes[filename] = hashlib.sha256(data).hexdigest()
        return data
    packed = read('.source.bin', rows*cols//2)
    scales = read('.scales.bin', rows*cols//16)
    inputs = struct.unpack('<'+'e'*(2*cols), read('.x.f16', 2*cols*2))
    actual = [struct.unpack('<'+'f'*(2*rows), read('-'+v+'.f32', 2*rows*4)) for v in ['b1', 'b2']]
    if not all(math.isfinite(v) for values in [inputs, *actual] for v in values):
        raise ValueError('nonfinite captured input/output')
    reference = [[], []]
    for row in range(rows):
        decoded = nvfp4_row(packed[row*cols//2:(row+1)*cols//2], scales[row*cols//16:(row+1)*cols//16])
        weights = struct.unpack('<'+'e'*cols, decoded)
        for lane in range(2):
            # FP16 products are exact in FP64; fsum avoids copying either GPU reduction tree.
            reference[lane].append(math.fsum(w*x for w, x in zip(weights, inputs[lane*cols:(lane+1)*cols]))*alpha)
    samples = sorted({i*(rows-1)//15 for i in range(16)})
    software = [[], []]
    for lane in range(2):
        for index in samples:
            simulated, half_only = singleton_row(packed[index*cols//2:(index+1)*cols//2],
                                                 scales[index*cols//16:(index+1)*cols//16],
                                                 inputs[lane*cols:(lane+1)*cols], alpha)
            observed = actual[0][lane*rows+index]
            software[lane].append({'row': index, 'native_b1': observed, 'software_b1': simulated,
                                   'bits_match': struct.pack('<f', observed) == struct.pack('<f', simulated),
                                   'half_block_only': half_only, 'reference': reference[lane][index]})
    lanes = []
    for lane in range(2):
        a, b = [v[lane*rows:(lane+1)*rows] for v in actual]
        ref = reference[lane]
        lanes.append({'lane': lane, 'b1': metrics(a, ref), 'b2': metrics(b, ref),
                      'b2_closer_rows': sum(abs(y-r) < abs(x-r) for x, y, r in zip(a, b, ref)),
                      'b1_closer_rows': sum(abs(x-r) < abs(y-r) for x, y, r in zip(a, b, ref)),
                      'equal_error_rows': sum(abs(x-r) == abs(y-r) for x, y, r in zip(a, b, ref)),
                      'singleton_software_samples': software[lane]})
    return {'operator': name, 'meta': meta, 'lanes': lanes, 'sha256': hashes,
            'reference': 'Independent NVFP4/E4M3 decode, exact FP16 products, FP64 fsum, global scale last',
            'scope': 'First-visit identical operands; not full-model quality or a token-gate waiver'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--operator', choices=sorted(NAMES), required=True)
    args = p.parse_args()
    try:
        print(json.dumps(analyze(args.directory, args.operator), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
        raise SystemExit('invalid projection evidence: '+str(exc)) from exc


if __name__ == '__main__':
    main()
