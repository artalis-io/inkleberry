#!/usr/bin/env python3
"""Pinned offline CPU layer-zero oracle. Model bytes/captures remain external.
SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from vision_reference import digest, vision_key
from vision_patch_reference import CASES, pinned_inventory
ROOT=Path(__file__).resolve().parents[1]
ROLES=['ln_1.weight','ln_1.bias','ln_2.weight','ln_2.bias','ls_1.gamma','ls_2.gamma',
       'self_attn.q_proj.weight','self_attn.q_proj.bias','self_attn.k_proj.weight','self_attn.k_proj.bias',
       'self_attn.v_proj.weight','self_attn.v_proj.bias','self_attn.out_proj.weight','self_attn.out_proj.bias',
       'mlp.c_fc.weight','mlp.c_fc.bias','mlp.c_proj.weight','mlp.c_proj.bias']
STAGES=['input','norm1','q','k','v','q_rotated','k_rotated','context','projected','residual','norm2','up','activated','down','output']


def load_reference(transformers_source,checkpoint,v0,full=False,cpu_only=True):
    """One pinned CPU loader shared by small and large block qualification."""
    if cpu_only:os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['HF_HUB_OFFLINE']='1'
    pin=json.loads((ROOT/'docs/design/vision-reference.json').read_text());source=transformers_source/'src'
    for name,item in pin['reference_sources'].items():
        path=source/('/'.join(item['url'].split('/src/')[1].split('/')[:-1]))/name
        if digest(path)!=item['sha256']:raise ValueError('reference source pin mismatch')
    for name,item in pin['checkpoint_metadata'].items():
        if digest(checkpoint/name)!=item['sha256']:raise ValueError('checkpoint metadata mismatch')
    environment=dict(python=platform.python_version(),packages={name:importlib.metadata.version(name) for name in ['torch','numpy','safetensors']})
    frozen=json.loads((ROOT/'test/fixtures/vision-v0.json').read_text())['environment']
    if environment['python']!=frozen['python'] or any(value!=frozen['packages'][name] for name,value in environment['packages'].items()):raise ValueError('frozen CPU reference environment required')
    sys.path.insert(0,str(source))
    import torch
    import numpy as np
    from safetensors import safe_open
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionEncoderLayer,Inkling2VisionModel,Inkling2VisionRotaryEmbedding,apply_rotary_pos_emb_vision,eager_attention_forward
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.vision_utils import get_vision_position_ids
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    config=Inkling2VisionConfig(**json.loads((checkpoint/'config.json').read_text())['vision_config']);config._attn_implementation='eager'
    if (config.hidden_size,config.num_attention_heads,config.hidden_act,config.rope_parameters)!=(1024,16,'gelu',dict(rope_theta=10000.0,rope_type='axial')):raise ValueError('unsupported block profile')
    inventory=pinned_inventory(v0/'vision-tensors.json')
    tensors={};hashes=[]
    with safe_open(checkpoint/'model-00001-of-00001.safetensors',framework='pt',device='cpu') as f:
        for name in (inventory if full else ['model.visual.backbone.layers.0.'+role for role in ROLES]):
            value=f.get_tensor(name)
            raw=value.view(torch.uint16).numpy().astype('<u2').tobytes();sha=hashlib.sha256(raw).hexdigest()
            if value.dtype!=torch.bfloat16 or sha!=inventory[name]['sha256']:raise ValueError('block weight identity mismatch')
            tensors[vision_key(name) if full else vision_key(name).removeprefix('layers.0.')]=value;hashes.append(sha)
    if full and (config.num_hidden_layers,config.projection_hidden_dim,config.text_hidden_size,config.projector_bias)!=(23,4096,2304,False):raise ValueError('unsupported complete encoder profile')
    with torch.device('meta'):layer=Inkling2VisionModel(config) if full else Inkling2VisionEncoderLayer(config)
    layer.load_state_dict(tensors,strict=True,assign=True);layer.eval();rotary=Inkling2VisionRotaryEmbedding(config)
    if full:layer.rotary_emb=rotary
    return torch,np,layer,rotary,apply_rotary_pos_emb_vision,eager_attention_forward,environment,hashes,tensors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['transformers-source','checkpoint','v0','inputs','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--native',type=Path,help='explicit same-input operator replay; not end-to-end')
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing evidence; output must be new')
    torch,np,layer,rotary,apply_rotary_pos_emb_vision,eager_attention_forward,environment,hashes,tensors=load_reference(a.transformers_source,a.checkpoint,a.v0)
    from transformers.vision_utils import get_vision_position_ids
    inputs_receipt=json.loads((a.inputs/'reference.json').read_text())
    a.output.mkdir();receipt=dict(format_version=1,mode='matched-operator-inputs' if a.native else 'end-to-end',cases=8,weight_sha256=hashes,files={},operands={},environment=environment,profile='inkling2-vision-bf16-v1',layer=0)
    def save(name,tensor,dtype='bf16'):
        if not torch.isfinite(tensor).all():raise ValueError('nonfinite oracle')
        path=a.output/name
        raw=tensor.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes() if dtype=='bf16' else tensor.contiguous().numpy().astype('<f8' if dtype=='f64' else '<f4').tobytes()
        path.write_bytes(raw);receipt['files'][name]=digest(path)
    for role,filename in [('layernorm_before.weight','norm1-weight'),('layernorm_before.bias','norm1-bias'),('layernorm_after.weight','norm2-weight'),('layernorm_after.bias','norm2-bias'),('lambda_1','scale1'),('lambda_2','scale2')]:save(filename+'.bf16',tensors[role])
    save('frequencies.f32',rotary.inv_freq,'f32')
    with torch.inference_mode():
        for w,h,c in CASES:
            tag=f'{w}x{h}-c{c}';rows,cols=(h+39)//40,(w+39)//40;positions=rows*cols*4+1
            name=f'{tag}.normalized.bf16';path=a.inputs/name
            if digest(path)!=inputs_receipt['files'][name]:raise ValueError('input reference mismatch')
            original=torch.from_numpy(np.frombuffer(path.read_bytes(),dtype='<u2').copy()).view(torch.bfloat16).reshape(positions,1024)
            grid=torch.tensor([[1,rows*2,cols*2]],dtype=torch.long)
            ids=get_vision_position_ids(grid,2);ids=torch.cat([torch.zeros((1,2),dtype=torch.long),ids+1])
            cosine,sine=rotary(original,ids);cu=torch.tensor([0,positions],dtype=torch.int32)
            native={}
            if a.native:
                for stage in STAGES:
                    path=a.native/f'{tag}.{stage}.bf16';width=4096 if stage in ['up','activated'] else 1024
                    raw=path.read_bytes()
                    if len(raw)!=positions*width*2:raise ValueError('native operand geometry mismatch')
                    native[stage]=torch.from_numpy(np.frombuffer(raw,dtype='<u2').copy()).view(torch.bfloat16).reshape(positions,width)
                    receipt['operands'][path.name]=digest(path)
                if not torch.equal(native['input'],original):raise ValueError('block input changed')
            if not a.native:
                captured={'input':original};hooks=[]
                for module,stage in [(layer.layernorm_before,'norm1'),(layer.self_attn.q_proj,'q'),(layer.self_attn.k_proj,'k'),(layer.self_attn.v_proj,'v'),(layer.self_attn.out_proj,'projected'),(layer.layernorm_after,'norm2'),(layer.mlp.fc1,'up'),(layer.mlp.fc2,'down')]:
                    hooks.append(module.register_forward_hook(lambda m,i,o,stage=stage:captured.__setitem__(stage,o.clone())))
                hooks.append(layer.self_attn.out_proj.register_forward_pre_hook(lambda m,i:captured.__setitem__('context',i[0].clone())))
                hooks.append(layer.layernorm_after.register_forward_pre_hook(lambda m,i:captured.__setitem__('residual',i[0].clone())))
                try:captured['output']=layer(original,cu_seqlens=cu,position_embeddings=(cosine,sine))
                finally:
                    for hook in hooks:hook.remove()
                captured['activated']=layer.mlp.activation_fn(captured['up'])
                qr,kr=apply_rotary_pos_emb_vision(captured['q'].reshape(positions,16,64),captured['k'].reshape(positions,16,64),cosine,sine)
                captured['q_rotated']=qr.reshape(positions,1024);captured['k_rotated']=kr.reshape(positions,1024)
                operands=captured
            else:
                operands=native
                captured=dict(input=original,norm1=layer.layernorm_before(native['input']),norm2=layer.layernorm_after(native['residual']))
                for stage,module,input_stage in [('q',layer.self_attn.q_proj,'norm1'),('k',layer.self_attn.k_proj,'norm1'),('v',layer.self_attn.v_proj,'norm1'),('projected',layer.self_attn.out_proj,'context'),('up',layer.mlp.fc1,'norm2'),('down',layer.mlp.fc2,'activated')]:captured[stage]=module(native[input_stage])
                qr,kr=apply_rotary_pos_emb_vision(native['q'].reshape(positions,16,64),native['k'].reshape(positions,16,64),cosine,sine)
                captured['q_rotated']=qr.reshape(positions,1024);captured['k_rotated']=kr.reshape(positions,1024)
                q,k,v=[native[stage].reshape(positions,16,64).transpose(0,1).unsqueeze(0) for stage in ['q_rotated','k_rotated','v']]
                context,_=eager_attention_forward(layer.self_attn,q,k,v,None,scaling=0.125,dropout=0.0)
                captured['context']=context.reshape(positions,1024)
                captured['residual']=native['input']+layer.lambda_1*native['projected']
                captured['activated']=layer.mlp.activation_fn(native['up'])
                captured['output']=native['residual']+layer.lambda_2*native['down']
            for stage in STAGES:save(f'{tag}.{stage}.bf16',captured[stage])
            for stage,module,input_stage in [('q',layer.self_attn.q_proj,'norm1'),('k',layer.self_attn.k_proj,'norm1'),('v',layer.self_attn.v_proj,'norm1'),('projected',layer.self_attn.out_proj,'context'),('up',layer.mlp.fc1,'norm2'),('down',layer.mlp.fc2,'activated')]:
                x=operands[input_stage].double();weight=module.weight.double();bias=module.bias.double()
                save(f'{tag}.{stage}.dot.f64',x@weight.T+bias,'f64')
                save(f'{tag}.{stage}.abs.f64',x.abs()@weight.abs().T+bias.abs(),'f64')
            # Independent higher-precision attention with all model BF16 boundaries.
            q,k,v=[operands[stage].reshape(positions,16,64).transpose(0,1).double() for stage in ['q_rotated','k_rotated','v']]
            scores=(q@k.transpose(-1,-2)).to(torch.bfloat16)
            scores=(scores*0.125).to(torch.bfloat16).double()
            probabilities=torch.softmax(scores,dim=-1).to(torch.bfloat16).double()
            attention=(probabilities@v).to(torch.bfloat16).transpose(0,1).reshape(positions,1024)
            save(f'{tag}.attention-f64.bf16',attention)
    (a.output/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Pinned CPU layer-zero reference exported:',receipt['mode'])


if __name__=='__main__':main()
