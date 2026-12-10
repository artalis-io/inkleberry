#!/usr/bin/env python3
"""Pinned complete single-image encoder oracle; all bulk data stays external."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json
from pathlib import Path
from vision_block_reference import load_reference
from vision_patch_reference import pinned_inventory,canonical_pixels
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['transformers-source','checkpoint','v0','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--fp32',action='store_true',help='Explicit separate FP32 numerical profile')
    p.add_argument('--logo',type=Path,default=ROOT/'logo-small.png')
    a=p.parse_args()
    if a.output.exists():p.error('preserve existing reference; output must be new')
    policy=json.loads((ROOT/('test/fixtures/vision-encoder-fp32-policy.json' if a.fp32 else 'test/fixtures/vision-encoder-policy.json')).read_text())
    if hashlib.sha256(a.logo.read_bytes()).hexdigest()!=policy['public_logo_sha256']:p.error('public image pin mismatch')
    torch,np,model,_,_,_,environment,_,_=load_reference(a.transformers_source,a.checkpoint,a.v0,full=True)
    if a.fp32:
        torch.set_float32_matmul_precision('highest')
        model=model.float()
        environment.update(vision_dtype='float32',matmul_precision='highest',mkldnn_enabled=torch.backends.mkldnn.enabled)
    from PIL import Image
    a.output.mkdir()
    inventory=pinned_inventory(a.v0/'vision-tensors.json')
    receipt=dict(format_version=1,profile=policy['profile'],mode='complete-encoder',environment=environment,weight_sha256={k:v['sha256'] for k,v in inventory.items()},cases=[],files={})
    if a.fp32:receipt['policy_sha256']=hashlib.sha256((ROOT/'test/fixtures/vision-encoder-fp32-policy.json').read_bytes()).hexdigest()
    def save(name,tensor,dtype='bf16'):
        if not torch.isfinite(tensor).all():raise ValueError('nonfinite encoder oracle')
        data=tensor.contiguous().view(torch.uint16).numpy().astype('<u2').tobytes() if dtype=='bf16' and not a.fp32 else tensor.contiguous().numpy().astype('<f4').tobytes()
        (a.output/name).write_bytes(data);receipt['files'][name]=hashlib.sha256(data).hexdigest()
    with torch.inference_mode():
        for case,(w,h,c) in enumerate(policy['cases']):
            if case==policy['public_logo_case']:
                image=torch.from_numpy(np.array(Image.open(a.logo).convert('RGB'),copy=True)).long()
                if tuple(image.shape)!=(h,w,c):raise ValueError('public image geometry changed')
            else:
                y=torch.arange(h)[:,None,None];x=torch.arange(w)[None,:,None];ch=torch.arange(c)[None,None,:]
                image=((17*x+31*y+79*ch)%256).long()
            stride=w*c+7;pixels=bytearray(h*stride);raw=image.to(torch.uint8).numpy().tobytes()
            for row in range(h):pixels[row*stride:row*stride+w*c]=raw[row*w*c:(row+1)*w*c]
            name=f'case-{case:02}.pixels';(a.output/name).write_bytes(pixels);receipt['files'][name]=hashlib.sha256(pixels).hexdigest()
            cells=canonical_pixels(torch,image);rows,cols=(h+39)//40,(w+39)//40
            save(f'case-{case:02}.canonical.f32',cells,'f32')
            captures={};hooks=[]
            hooks.append(model.pre_layernorm.register_forward_hook(lambda m,i,o:captures.__setitem__(0,o.clone())))
            for layer in range(23):hooks.append(model.layers[layer].register_forward_hook(lambda m,i,o,layer=layer:captures.__setitem__(layer+1,o.clone())))
            hooks.append(model.merger.register_forward_pre_hook(lambda m,i:captures.__setitem__(24,i[0].clone())))
            hooks.append(model.merger.linear_1.register_forward_hook(lambda m,i,o:captures.__setitem__(25,o.clone())))
            hooks.append(model.merger.linear_2.register_forward_pre_hook(lambda m,i:captures.__setitem__(26,i[0].clone())))
            try:result=model(cells,torch.tensor([[1,rows,cols]],dtype=torch.long))
            finally:
                for hook in hooks:hook.remove()
            captures[27]=result.pooler_output
            if len(captures)!=28:raise ValueError('incomplete encoder trace')
            for boundary,tensor in captures.items():save(f'case-{case:02}-stage-{boundary:02}.{"f32" if a.fp32 else "bf16"}',tensor)
            receipt['cases'].append(dict(width=w,height=h,channels=c,stride=stride,rows=rows,cols=cols))
            print('complete CPU encoder FP32' if a.fp32 else 'complete CPU encoder BF16',case,'tokens',rows*cols,flush=True)
            del captures,result,cells,image
    (a.output/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
