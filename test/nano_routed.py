# SPDX-License-Identifier: Apache-2.0
"""Single active W2 output. Exact order, 2e-7 weights, 2e-6 mixed output error."""
import json
from math import isclose, prod
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from nano_reference import expert, route

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from mistral_layout import layout

logits = [1]+[0]*510+[-1]
bias = [0]*511+[1]
selected = route(logits, bias, 10)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'routed.safetensors'
    header, data = {}, bytearray()
    roles = layout()

    def add(key, values):
        dtype, shape = roles[key]
        size = prod(shape)*(4 if dtype == 'F32' else 1)
        if len(values) != size:
            raise ValueError(key)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data)+size])
        data.extend(values)

    add('layers.5.router_biases', struct.pack('<512f', *bias))
    expected = []
    for i, weight in selected:
        prefix = f'layers.5.experts.{i}.'
        w1 = bytearray(4096*384)
        w1[0], w1[16], w1[384] = 2, 0x40, 0xA
        scales = bytearray([127])*(4096*24)
        scales[1] = 126
        w2 = bytearray(768*2048)
        w2[0] = 0x72
        gain = i % 5 - 2
        add(prefix+'w1.weight', w1)
        add(prefix+'w1.weight_scale', scales)
        add(prefix+'w2.weight', w2)
        add(prefix+'w2.weight_scale', bytes([127+gain])*(768*128))
        value, = expert([1, 0.5], [[1, 1], [-1, 0]], [[2**gain, 6*2**gain]])
        expected.append(value)
    raw = json.dumps(header).encode()
    with path.open('wb') as f:
        f.write(len(raw).to_bytes(8, 'little')+raw)
        f.write(data)
    lines = subprocess.check_output([sys.argv[1], path], text=True).splitlines()
    if len(lines) != 11:
        raise ValueError('incomplete expert trace')
    for j, (i, weight) in enumerate(selected):
        chosen, score, value = lines[j].split()
        if int(chosen) != i or not isclose(float(score), weight, abs_tol=2e-7):
            raise ValueError(f'wrong expert or weight at {j}')
        if not isclose(float(value), expected[j], rel_tol=2e-6, abs_tol=2e-6):
            raise ValueError(f'wrong contribution at {j}')
    total = sum(v*w for v, (_, w) in zip(expected, selected))
    if not isclose(float(lines[-1]), total, rel_tol=2e-6, abs_tol=2e-6):
        raise ValueError('wrong aggregation')
    print(f'route 10/10, absolute aggregate error {abs(float(lines[-1])-total):.4g}')
