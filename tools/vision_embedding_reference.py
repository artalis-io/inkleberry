#!/usr/bin/env python3
"""Independent FP64 normalization / explicit BF16 rounding policy diagnostic.

Optional safetensors/Torch used only to read two original BF16 operands on CPU.
Does not emulate the CUDA reduction tree or change inference/reference defaults.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import json
import math
from pathlib import Path
import struct
from vision_reference import digest, ROOT
from compare_vision_handoff import vector


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    if bits & 0x7f800000 == 0x7f800000:
        raise ValueError('nonfinite BF16 operand')
    bits = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def normalize(x, w, epsilon, intermediate):
    if not x or len(x) != len(w) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('invalid normalization operands')
    if not all(math.isfinite(v) for v in x+w):
        raise ValueError('nonfinite normalization operand')
    scale = 1/math.sqrt(math.fsum(v*v for v in x)/len(x)+epsilon)
    normalized = [v*scale for v in x]
    if intermediate:
        normalized = [bf16(v) for v in normalized]
    return [bf16(v*weight) for v, weight in zip(normalized,w)]


def metrics(a, b):
    if len(a) != len(b) or not a:
        raise ValueError('unaligned normalization output')
    return dict(elements=len(a), bit_matches=sum(struct.pack('<f',x)==struct.pack('<f',y) for x,y in zip(a,b)),
                rmse=math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/len(a)),
                maximum_absolute=max(abs(x-y) for x,y in zip(a,b)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing evidence')
    pin=json.loads((ROOT/'test/fixtures/inkling-golden-v1.json').read_text())
    model=a.checkpoint/'model-00001-of-00001.safetensors'
    if digest(model)!=pin['files'][model.name]:p.error('checkpoint identity mismatch')
    import torch
    from safetensors import safe_open
    with safe_open(model,framework='pt',device='cpu') as f:
        x=f.get_slice('model.llm.embed.weight')[40:41].reshape(-1)
        w=f.get_tensor('model.llm.embed_norm.weight')
        if x.dtype!=torch.bfloat16 or w.dtype!=torch.bfloat16 or x.numel()!=2304 or w.numel()!=2304:
            raise ValueError('unexpected source embedding operands')
        x,w=x.float().tolist(),w.float().tolist()
    config=json.loads((a.checkpoint/'config.json').read_text())
    epsilon=config['text_config']['rms_norm_eps']
    if epsilon!=1e-6:raise ValueError('checkpoint/native embedding epsilon differs')
    native=vector(a.native/'case-0-p0-embedding.f32',2304)
    reference=vector(a.reference/'case-0-p0-embedding.f32',2304)
    policies={'one_final_bf16_cast':normalize(x,w,epsilon,False),
              'intermediate_and_final_bf16_cast':normalize(x,w,epsilon,True)}
    report=dict(token=40,epsilon=epsilon,collector_sha256=digest(Path(__file__)),
                checkpoint_sha256=pin['files'][model.name],
                native_vector_sha256=digest(a.native/'case-0-p0-embedding.f32'),
                reference_vector_sha256=digest(a.reference/'case-0-p0-embedding.f32'),
                reference='FP64 fsum variance, independent BF16 RNE; not a CUDA reduction-tree emulator',
                policies={name:{'native':metrics(native,v),'reference':metrics(reference,v)} for name,v in policies.items()})
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report['policies'],indent=2))


if __name__=='__main__':main()
