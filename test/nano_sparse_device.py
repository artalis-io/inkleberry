# SPDX-License-Identifier: Apache-2.0
"""Pipe only M4d's six validated sparse operands to a fresh guarded device run."""
import subprocess
import sys

probe, root, runtime, device = sys.argv[1:]
data = subprocess.check_output([probe, root])
gdp = 6*(16896*2+24*64*128+1536+3072)
experts = 512+768+10+10+7680+768
rows = 2049*(256+256+128)+4096+512+4
start = (gdp+experts)*4
end = start+rows*4
if len(data) != end+(2048+4096)*4:
    raise ValueError('unexpected M4d trace extent')
subprocess.run([sys.executable, '-B', 'tools/run_cuda_smoke.py', runtime, device],
               input=data[start:end], check=True)
