#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Exact host launch/argument oracle against the frozen v0.1.0 C driver.
This verifies dispatch semantics, not CUDA arithmetic or performance.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--cc', default='cc')
parser.add_argument('--flags', default='')
parser.add_argument('--ldflags', default='')
parser.add_argument('--host', default='libinkleberry.a')
args = parser.parse_args()
fixture = ROOT / 'test/fixtures/forward/v010.c'
if hashlib.sha256(fixture.read_bytes()).hexdigest() != '6783e9eef00c9dcbd5fa89b34bc8880e020eb91f5cc0ccfa79c2ea2b10783aca':
    raise SystemExit('frozen forward fixture changed')
header = (ROOT / 'src/cuda_abi.h').read_text()
source = fixture.read_text() + (ROOT / 'src/engine/engine_forward_phases.h').read_text()
called = set(re.findall(r'\b(ifn_launch_\w+|ifn_cuda_memcpy_d2d_async)\s*\(', source))
stubs = '''#include "engine_internal.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
unsigned char ifn_test_forward_bytes[2][1048576];
size_t ifn_test_forward_sizes[2];
unsigned ifn_test_forward_side;
static void ifn_trace_append(const void *p, size_t n) {
 size_t *size = &ifn_test_forward_sizes[ifn_test_forward_side];
 assert(n <= 1048576 - *size);
 memcpy(ifn_test_forward_bytes[ifn_test_forward_side] + *size, p, n); *size += n;
}
void ifn_vision_session_apply(ifn_session *s, int32_t p, int32_t n, float *d) {(void)s;(void)p;(void)n;(void)d;abort();}
void ifn_ar_check(ifn_session *s, int rc, const char *op) {(void)s; (void)rc; (void)op;}
void ifn_spec_commit(ifn_session *s, const float *taps, int32_t batch, const int32_t *pos) {
 (void)s; ifn_trace_append("spec",5); ifn_trace_append(&taps,sizeof taps);
 ifn_trace_append(&batch,sizeof batch); ifn_trace_append(&pos,sizeof pos);
}
'''
found = set()
for returns, name, parameters in re.findall(r'^(void|int32_t) (\w+)\(([^\n]+)\);', header, re.M):
    if name not in called:
        continue
    found.add(name)
    stubs += f'{returns} {name}({parameters}) {{\n ifn_trace_append("{name}",sizeof "{name}");\n'
    for parameter in parameters.split(','):
        variable = parameter.strip().split()[-1]
        if parameter.count('*') > 1:
            if 'n_streams' not in parameters:
                raise SystemExit('unreviewed nested launch argument')
            stubs += f' {{unsigned char present = {variable} != NULL; ifn_trace_append(&present,1); if ({variable}) ifn_trace_append({variable}, (size_t)n_streams * sizeof *{variable});}}\n'
        else:
            stubs += f' ifn_trace_append(&{variable},sizeof {variable});\n'
    stubs += (' return 0;\n' if returns != 'void' else '') + '}\n'
if found != called:
    raise SystemExit('missing launch stubs: ' + str(called - found))
flags = shlex.split(args.flags)
includes = ['-Iinclude'] + ['-I' + str(p) for p in (ROOT / 'src').iterdir() if p.is_dir()] + ['-Isrc']
cc = shlex.split(args.cc)
with tempfile.TemporaryDirectory(prefix='ifn-forward-trace-') as tmp:
    tmp = Path(tmp)
    (tmp / 'stubs.c').write_text(stubs)
    command = cc + flags + includes + ['-std=c11', '-Wall', '-Wextra', '-Werror']
    subprocess.run(command + ['-Difn_ar_forward=ifn_test_forward_original', '-c', str(fixture), '-o', str(tmp / 'original.o')], cwd=ROOT, check=True)
    subprocess.run(command + ['test/forward_trace.c', str(tmp / 'stubs.c'), str(tmp / 'original.o'),
                              'src/engine/engine_forward.c', 'src/engine/engine_layout.c',
                              'src/engine/engine_bind.c', args.host, '-lm'] + shlex.split(args.ldflags) + ['-o', str(tmp / 'trace')], cwd=ROOT, check=True)
    subprocess.run([str(tmp / 'trace')], check=True)
print('128 exact launch/argument traces match the frozen v0.1.0 driver')
