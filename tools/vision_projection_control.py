#!/usr/bin/env python3
"""Same-input original-weight vs represented-weight first-projection diagnostic.

Reuses the existing independent projection oracle; optional Torch reads original
BF16 checkpoint tensors on CPU only. No simulated GPU output or new tolerance.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import json
import math
from pathlib import Path
import struct
from projection_reference import analyse, bf16_row, exact
from batch2_projection_reference import metrics
from vision_reference import digest, ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing evidence')
    model=a.checkpoint/'model-00001-of-00001.safetensors'
    expected=json.loads((ROOT/'test/fixtures/inkling-golden-v1.json').read_text())['files'][model.name]
    if digest(model)!=expected:p.error('checkpoint identity mismatch')
    result=analyse(a.captures,run=0)
    if result['arithmetic']['bound_violations']:
        raise ValueError('native first-projection arithmetic failed existing bound')
    x=struct.unpack('<2304e',exact(a.captures/'projection-0.x.f16',2304*2))
    import torch
    from safetensors import safe_open
    source=[];hashes={}
    roles=[('attn.wq_du.weight',3072),('attn.wr_du.weight',384),
           ('attn.gate_attn.weight',3072),('attn.attn_sink_proj.weight',24)]
    with safe_open(model,framework='pt',device='cpu') as f:
        for suffix,rows in roles:
            name='model.llm.layers.0.'+suffix;w=f.get_tensor(name)
            if w.dtype!=torch.bfloat16 or tuple(w.shape)!=(rows,2304):
                raise ValueError('source first-projection geometry/dtype mismatch')
            raw=w.view(torch.uint16).numpy().astype('<u2').tobytes()
            import hashlib
            hashes[name]=hashlib.sha256(raw).hexdigest()
            for i in range(rows):
                row=struct.unpack('<2304e',bf16_row(raw[i*4608:(i+1)*4608]))
                source.append(math.fsum(v*t for v,t in zip(row,x)))
    if len(source)!=6552:raise ValueError('source concatenation width mismatch')
    native=result['observed'];represented=result['reference']
    record=dict(collector_sha256=digest(Path(__file__)),checkpoint_sha256=expected,
        operand_hashes=hashes, prepared_elements_verified=result['prepared_elements_verified'],
        native_arithmetic=result['arithmetic'],
        native_vs_original_same_input=metrics(native,source),
        represented_vs_original_same_input=metrics(represented,source),
        native_vs_represented_same_input=metrics(native,represented),
        scope='First-token Q/R/G/S, identical captured FP16 input; original BF16 weights vs actual packed representation. '
              'Original-weight output is independent FP64, NOT a measured native source-precision run. '
              'Does not attribute all downstream model differences.')
    with a.output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in record.items() if k.endswith('same_input')},indent=2))


if __name__=='__main__':main()
