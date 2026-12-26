# SPDX-License-Identifier: Apache-2.0
"""All indices exact, active MQA outputs within 5e-5 absolute (2048 FP32 terms)."""
from math import isfinite
import subprocess
import sys

from nano_reference import attention, index

rows = subprocess.check_output([sys.argv[1]], text=True).splitlines()
if len(rows) != 4:
    raise ValueError('incomplete sparse trace')
errors = []
for n, row in zip((1, 2047, 2048, 2049), rows):
    fields = row.split()
    ids = index([[1], [-1], [2], [1]], [1]*4, [[i//2] for i in range(n)])
    if list(map(int, fields[:-16])) != ids:
        raise ValueError(f'wrong sparse selection at length {n}')
    keys = [[i % 2] for i in range(n)]
    values = [[2048 if i == 1 else i % 2] for i in range(n)]
    for h, actual in enumerate(fields[-16:]):
        value, = attention([h/16], keys, values, ids)
        diff = abs(float(actual)-value)
        if not isfinite(diff) or diff > 5e-5:
            raise ValueError(f'wrong output at length {n} head {h}: {diff}')
        errors.append(diff)
print(f'sparse MQA max abs {max(errors):.4g}, mean abs {sum(errors)/len(errors):.4g}')
