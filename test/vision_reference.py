#!/usr/bin/env python3
"""Dependency-free checks against frozen, externally executed processor outputs.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main():
    program = str(Path(sys.argv[1]).resolve())
    fixture = json.loads((Path(__file__).parent / 'fixtures/vision-v0.json').read_text())
    if sys.byteorder != 'little':
        raise SystemExit('vision oracle bridge requires little-endian host')
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for case in fixture['cases']:
            w, h, c = case['width'], case['height'], case['channels']
            stride = w*c+7
            raw = bytearray((h-1)*stride+w*c)
            for y in range(h):
                for x in range(w):
                    for channel in range(c):
                        raw[y*stride+x*c+channel] = (17*x+31*y+79*channel) % 256
            if hashlib.sha256(raw).hexdigest() != case['input_sha256']:
                raise AssertionError('fixture input identity')
            (folder/'input').write_bytes(raw)
            subprocess.run([program, str(w), str(h), str(c), str(stride),
                            str(folder/'input'), str(folder/'output')], check=True)
            actual = (folder/'output').read_bytes()
            if len(actual) != case['tokens']*40*40*3*4:
                raise AssertionError('pixel byte count')
            if hashlib.sha256(actual).hexdigest() != case['fp32_sha256']:
                raise AssertionError(case['case'] + ': FP32 differs from pinned processor')
            # Independently pin the future encoder-boundary BF16 RNE cast. This
            # is a host fixture, NOT evidence of a native CUDA BF16 conversion.
            bf16 = bytearray()
            for (bits,) in struct.iter_unpack('<I', actual):
                rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
                bf16.extend(struct.pack('<H', rounded))
            if hashlib.sha256(bf16).hexdigest() != case['bf16_sha256']:
                raise AssertionError('reference BF16 rounding fixture')
    print(f"{len(fixture['cases'])} pinned RGB/RGBA preprocessing oracles passed")


if __name__ == '__main__':
    main()
