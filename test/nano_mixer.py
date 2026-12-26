# SPDX-License-Identifier: Apache-2.0
"""Full-shape sparse BF16 fixture. Only the leading two key lanes and one
value lane per head are active, permitting an independent small matrix oracle.
Require exact BF16 results and 2e-6 absolute on the FP32 state (five steps).
"""
import json
from math import isfinite, prod, sqrt
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from nano_reference import bf, conv, delta, sigmoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from mistral_layout import layout

TAPS = [0.125, -0.25, 0.5, 1]
KEYS = [[1, 0.5], [-0.5, 1], [1, -1]]
VALUES = [0.25, 1, -0.5]


def fixture(path, bad=False):
    header = {}
    offset = 0
    prefix = 'layers.0.attention.'
    for name, (dtype, shape) in layout().items():
        if name.startswith(prefix):
            end = offset + 2*prod(shape)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
    if bad:
        header[prefix+'wk.weight']['shape'] = [3072, 9216]
    data = json.dumps(header).encode()
    with path.open('wb') as f:
        f.write(len(data).to_bytes(8, 'little') + data)
        base = f.tell()
        f.truncate(base+offset)

        def put(name, row, values, column=0):
            info = header[prefix+name]
            width = info['shape'][1] if len(info['shape']) == 2 else 1
            f.seek(base+info['data_offsets'][0]+2*(row*width+column))
            for x in values:
                f.write(struct.pack('<f', x)[2:])

        for h in range(24):
            put('wq.weight', 128*h, [1 + h/32])
            put('q_conv1d.weight', 128*h, TAPS)
            for j in range(3):
                idx = 3*h+j
                for d in range(2):
                    put('wk.weight', 128*idx+d, [KEYS[j][d]])
                    put('k_conv1d.weight', 128*idx+d, TAPS)
                put('wv.weight', 64*idx, [VALUES[j]])
                put('v_conv1d.weight', 64*idx, TAPS)
                put('w_beta.weight', idx, [j-1])
            put('w_decay.weight', h, [0.5])
            put('decay.dt_bias', h, [-0.25])
            put('decay.A_log', h, [0.25])
            put('wo_gate.weight', 64*h, [1])
            put('o_norm.weight', 64*h, [1])
            put('wo.weight', h, [0.5], 64*h)


def reference():
    states = [[[0, 0]] for _ in range(24)]
    history = []
    for step, x in enumerate([1, 0.5, -1, 2, 0.25, 1]):
        if step == 5:
            states = [[[0, 0]] for _ in range(24)]
            history.clear()
        history.append(x)

        def channel(mult):
            return bf(conv([bf(t*mult) for t in history], TAPS))

        for h in range(24):
            q = channel(1+h/32)
            states[h], y = delta(states[h], [q, 0],
                                 [[channel(v) for v in k] for k in KEYS],
                                 [[channel(v)] for v in VALUES],
                                 0.25, -0.25, x/2, [-x, 0, x])
            u = bf(y[0]/8) * x * sigmoid(x)  # two active lanes, 128 physical
            gated = bf(u / sqrt(u*u/64 + 1e-5))
            yield [bf(x*(1+h/32)), q, *states[h][0], gated, bf(gated/2)]


def compare(rows):
    expected = list(reference())
    if len(rows) != len(expected):
        raise ValueError('incomplete trace')
    errors = []
    for i, (row, want) in enumerate(zip(rows, expected)):
        if len(row) != 6:
            raise ValueError('incomplete row')
        for j, (x, y) in enumerate(zip(row, want)):
            error = abs(x-y)
            if not isfinite(x) or error > (2e-6 if j in (2, 3) else 0):
                raise ValueError(f'step {i//24} head {i%24} field {j}: {x} vs {y}')
            if j in (2, 3):
                errors.append(error)
    print(f'GDP state max abs {max(errors):.4g}, mean abs {sum(errors)/len(errors):.4g}')


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'slice.safetensors'
    fixture(path, True)
    if subprocess.run([sys.argv[1], path], stdout=subprocess.DEVNULL).returncode != 1:
        raise ValueError('transposed projection admitted')
    fixture(path)
    trace = subprocess.check_output([sys.argv[1], path], text=True)
    rows = [[struct.unpack('f', struct.pack('f', float(x)))[0] for x in line.split()]
            for line in trace.splitlines()]
    compare(rows)
    for row, field in [(24, 2), (120, 3), (0, 5)]:
        rows[row][field] += 0.25
        try:
            compare(rows)
        except ValueError:
            rows[row][field] -= 0.25
        else:
            raise ValueError('corruption undetected')
