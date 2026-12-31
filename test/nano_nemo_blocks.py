# SPDX-License-Identifier: Apache-2.0
"""Offline binding of reviewed NVIDIA NeMo Automodel methods, without module setup."""
from __future__ import annotations

import ast
import hashlib
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from nano_nemo_gdp import reference


# NVIDIA-NeMo/Automodel 24c5cfc7bb12a0f4007d78cdc04c0a12f220b549
# Apache-2.0. Use only separately supplied originals. Methods run unbound
# on isolated fixtures. No decorators, distributed or accelerator initialization.
SOURCES = {
    'regions': ('fd4861f894291b65eb03e1d082ab7d2077951089e076085e30fc2c61e638e038',
                '_mix _written read_chain write_factors_chain'),
    'layers': ('88d3939ef35ee2fba6d9b9f3ceecca76eb1279f3145620e255957b1b1ccca2fd',
               'read_streams write_streams Nemotron4WideResidualRead.forward '
               'Nemotron4WideResidualConnection.forward Nemotron4Block.forward '
               'Nemotron4ShortcutMoEBlock.forward Nemotron4ShortcutMoEBlock._forward_regions '
               'Nemotron4Attention.forward'),
    'gdp': ('f8220455d4584e67e7eafdde797c7e3728ff05ed44ac01cf4848a9bc067922bc',
            'Nemotron4GDPMixer._convolve Nemotron4GDPMixer.forward'),
    'moe': ('fbd6c9955d03d78c078e6bf92c1e8b28ab2e942e8d0303e8c30a936630b0dad1',
            'clamped_relu2 _routed_clamped_relu2 Nemotron4MLP.forward Nemotron4MoE.forward'),
    'model': ('7a91fd79e2585f523c4bafc11af7788cf2d6f050c581519d25e360a28b2868a8',
              'Nemotron4TextModel.forward'),
}


def sdpa_inputs(q, k, v, mask, backend):
    if backend != 'sdpa' or mask is not None or q.shape[1] > 2048:
        raise ValueError('only unpadded, short causal attention is supported')
    return (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dict(is_causal=True, enable_gqa=True))


def methods(directory, rounded_read=False, fp32_conv=False):
    env = reference(directory/'gdp.py')
    for stem, (digest, names) in SOURCES.items():
        path = directory/(stem+'.py')
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f'unreviewed NeMo {stem}')
        tree = ast.parse(source)
        selected = []
        for name in names.split():
            nodes = tree.body
            for part in name.split('.'):
                node, = [x for x in nodes if isinstance(x, (ast.ClassDef, ast.FunctionDef))
                         and x.name == part]
                nodes = node.body
            if not isinstance(node, ast.FunctionDef) or node.decorator_list:
                raise ValueError(name)
            node.name = name.replace('.', '_')
            selected.append(node)
        tree.body = selected
        exec(compile(tree, str(path), 'exec'),
             env)
    def read(streams, weights):
        factors = weights.bfloat16().float() if rounded_read else weights
        return env['read_chain'](streams, factors)

    env.update(_READ=read, _WRITE=env['write_factors_chain'], fp32_conv=fp32_conv,
               preprocess_args_and_kwargs_for_attn=sdpa_inputs,
               postprocess_output_for_attn=lambda x, backend: x.transpose(1, 2))
    return SimpleNamespace(**env)


def bind(ref, name, **fields):
    obj = SimpleNamespace(**fields)
    if name == 'ShortcutMoEBlock' and obj.regions is not None:
        obj._forward_regions = partial(ref.Nemotron4ShortcutMoEBlock__forward_regions, obj)
    return partial(getattr(ref, 'Nemotron4'+name+'_forward'), obj)


def mixer(ref, read):
    # Repack the checkpoint's per-head update triplets to the update-major
    # ordering consumed by the actual NeMo sequence loop and Conv1d.
    def rows(name, triple):
        w = read('attention.'+name+'.weight')
        return w.unflatten(0, (24, 3, -1)).transpose(0, 1).flatten(0, 2) if triple else w

    projection = torch.cat([rows(name, multi) for name, multi in (
        ('wo_gate', False), ('wv', True), ('wk', True), ('wq', False),
        ('w_beta', True), ('w_decay', False))])
    taps = torch.cat([rows(k+'_conv1d', k != 'q') for k in 'vkq']).unsqueeze(1)
    decay = ref.Nemotron4GDPDecay(24, None).to(taps.device)
    for name in ('dt_bias', 'A_log'):
        getattr(decay, name).copy_(read('attention.decay.'+name))
    norm = ref.Nemotron4GatedRMSNorm(1536, 64, 1e-5, torch.bfloat16).to(taps.device)
    norm.weight.copy_(read('attention.o_norm.weight'))
    obj = SimpleNamespace(
        widths=(1536, 16896, 72, 24), num_heads=24, num_groups=24, num_householder=3,
        head_dim=64, key_head_dim=128, value_dim=1536, fp32_update_gate=True,
        conv_blocks=(4608, 9216, 3072), document_conv=None, compile_conv=False,
        conv1d=partial(F.conv1d, weight=taps, padding=3, groups=16896),
        in_proj=partial(F.linear, weight=projection), _fp32_params=decay,
        kernel=ref.gated_delta_product_loop, norm=norm,
        out_proj=partial(F.linear, weight=read('attention.wo.weight')))
    if hasattr(ref, 'gdp_recur'):
        obj.kernel = ref.gdp_recur
        obj.norm = partial(ref.gdp_gate, gain=norm.weight)
        obj._fp32_params = lambda x: ref.gdp_decay(decay.A_log, x, decay.dt_bias, None)
    if ref.fp32_conv:
        # Keep the real NeMo loop and layer forward. Only defer narrowing
        # of the convolution result until after SiLU.
        widths = obj.conv_blocks

        def convolve(x, rows):
            if rows is not None:
                raise ValueError('only unpadded sequences')
            y = F.conv1d(x.float().transpose(1, 2), taps.float(), padding=3, groups=16896)
            return F.silu(y[..., :x.shape[1]]).transpose(1, 2).to(x.dtype).split(widths, -1)

        obj._convolve = convolve
    else:
        obj._convolve = partial(ref.Nemotron4GDPMixer__convolve, obj)
    return partial(ref.Nemotron4GDPMixer_forward, obj)


def attention(ref, linear):
    return bind(ref, 'Attention', backend=SimpleNamespace(attn='sdpa'),
                indexer=SimpleNamespace(index_topk=2048, loss_coeff=0),
                num_heads=16, num_kv_heads=1, head_dim=256,
                attn_func=F.scaled_dot_product_attention,
                **{name+'_proj': linear('attention.w'+name) for name in 'qkvo'})
