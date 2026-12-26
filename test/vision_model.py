#!/usr/bin/env python3
"""Sparse metadata fixtures: no private data/model weights or bulk allocation."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from ifn_test_files import sparse_resize, allocated_bytes

binary = sys.argv[1]
specs = json.loads(subprocess.check_output([binary, '--schema'], text=True))
assert len(specs) == len({s['name'] for s in specs}) == 422
header, payload = {}, 0
for s in specs:
    size = 2
    for d in s['shape']:
        size *= d
    header[s['name']] = dict(dtype='BF16', shape=s['shape'], data_offsets=[payload, payload + size])
    payload += size
assert payload == 636512256

def run(path, h, invalid=False, small=False, size=payload):
    raw = json.dumps(h, separators=(',', ':')).encode()
    with path.open('wb') as f:
        f.write(struct.pack('<Q', len(raw)))
        f.write(raw)
        sparse_resize(f, 8 + len(raw) + size)
    if allocated_bytes(path) > 1024 * 1024:
        raise SystemExit('Refusing materialized sparse vision fixture')
    args = [binary] + (['--small'] if small else []) + (['--invalid'] if invalid else []) + [str(path)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if result.returncode or 'Sanitizer' in result.stderr or 'runtime error:' in result.stderr:
        raise SystemExit(result.stdout + result.stderr)

with tempfile.TemporaryDirectory(prefix='ifn-vision-schema-') as folder:
    path = Path(folder) / 'weights'
    run(path, header)
    if len(sys.argv) > 2:
        subprocess.run([sys.argv[2], str(path)], check=True, timeout=60)
    run(path, dict(reversed(list(header.items()))))
    mixed = deepcopy(header)
    mixed['model.llm.unrelated'] = dict(dtype='U8', shape=[0], data_offsets=[0, 0])
    run(path, mixed)
    # Mutations preserve byte extents and reach model-role validation.
    for label in ('patch-transpose', 'projector-rank', 'dtype', 'missing', 'extra', 'layer23'):
        h = deepcopy(header)
        if label == 'patch-transpose':
            h['model.visual.backbone.embeddings.patch_embedding.weight']['shape'] = [1200, 1024]
        elif label == 'projector-rank':
            h['model.visual.proj_out.weight']['shape'] = [2304 * 4096]
        elif label == 'dtype':
            t = h['model.visual.backbone.layers.22.ln_1.weight']
            t.update(dtype='U8', shape=[2048])
        elif label == 'missing':
            h['unrelated'] = h.pop('model.visual.backbone.embeddings.class_embedding')
        elif label == 'extra':
            h['model.visual.unknown'] = dict(dtype='U8', shape=[0], data_offsets=[0, 0])
        else:
            h['model.visual.backbone.layers.23.ls_1.gamma'] = h.pop('model.visual.backbone.layers.22.ls_1.gamma')
        run(path, h, True)
    # Construct the wide fixture independently from Mini, including offsets.
    # A same-size transpose must fail even when the file itself is valid.
    role = 'model.visual.proj_out.weight'
    wide = deepcopy(header)
    wide[role]['shape'] = [4608, 4096]
    wide[role]['data_offsets'][1] = 655386624
    run(path, header, invalid=True, small=True)
    run(path, wide, small=True, size=655386624)
    if sys.argv[3:] == ['--small-owner']:
        subprocess.run([sys.argv[2], str(path), '--small'], check=True, timeout=120)
    run(path, wide, invalid=True, size=655386624)
    wide[role]['shape'].reverse()
    run(path, wide, invalid=True, small=True, size=655386624)
print('vision: Mini and Small sparse bindings, cross-width rejection and role mutations passed')
