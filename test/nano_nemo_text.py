# SPDX-License-Identifier: Apache-2.0
"""Short, teacher-forced NeMo-method reference. No native trace as input."""
import argparse
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from nano_nemo_blocks import attention, bind, methods, mixer
from nano_real import LITERAL_TOKENS, TURN_TOKENS, inventory
from nano_ordered import device_profile, dot
from mistral_layout import PATTERN


def checkpoint(root, device='cpu'):
    locations = {}
    report = inventory(root, full=True, locations=locations)
    print(report['revision'], report['tensor_count'], torch.__version__, flush=True)

    def read(name):
        path, offset, kind, shape = locations[name]
        data = np.memmap(root/path, dtype={'BF16': '<u2', 'F32': '<f4', 'U8': 'u1'}[kind],
                         mode='c', offset=offset, shape=shape)
        t = torch.from_numpy(data)
        return (t.view(torch.bfloat16) if kind == 'BF16' else t).to(device)

    return read


def fp4(get, stem):
    data = get(stem+'.weight')
    scale = get(stem+'.weight_scale')
    if (scale == 255).any():
        raise ValueError('reserved E8M0 scale')
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=data.device)
    lut = torch.cat((levels, -levels))
    packed = torch.stack((data & 15, data >> 4), dim=-1).reshape(*scale.shape, 32)
    weights = torch.ldexp(lut[packed.long()], scale.int().unsqueeze(-1)-127)
    return weights.flatten(1).bfloat16()


def fp8(tensor, scale=None):
    x = tensor.float().unflatten(-1, (-1, 32))
    if scale is None:
        peak = x.abs().amax(dim=-1)
        scale = torch.exp2(torch.ceil(torch.log2(torch.where(peak == 0, 448., peak)/448.)))
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError('invalid MXFP8 scale')
    s = scale.unsqueeze(-1)
    rounded = (x/s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (rounded*s).flatten(-2).bfloat16()


def norm(weight):
    def apply(x):
        return F.rms_norm(x.float(), (weight.numel(),), weight.float(), eps=1e-5).to(x.dtype)

    apply.weight = weight
    return apply


def experts(ref, get, routes, fixed):
    projection = serial_linear if getattr(ref, 'serial_route', False) else F.linear

    def gate(x, valid, mesh):
        logits = projection(x.float(), get('gate.weight').float())
        bias = get('router_biases')
        if hasattr(ref, 'route'):
            weights, ids = ref.route(logits, bias)
        else:
            scores = logits.sigmoid()
            ranks = scores+bias
            order = ranks.argsort(dim=1, descending=True, stable=True)
            ids = order[:, :10]
            selected = scores.gather(1, ids)
            weights = 3.16*(selected/selected.sum(1, keepdim=True))
        detail = None
        if getattr(ref, 'router_detail', False):
            detail = torch.cat((logits, bias.float().expand_as(logits), weights.float()), 1)
        routes.append((ids, detail))
        return weights, ids, None

    def apply(x, valid, weights, ids):
        # Stream just the selected weights. Retain all ten expert contributions.
        out = torch.empty((*ids.shape, x.shape[-1]), dtype=x.dtype, device=x.device)
        for expert in ids.unique().tolist():
            token, slot = torch.where(ids == expert)
            stem = f'experts.{expert}.'
            # A later token may share this expert. In the fixed control,
            # keep both GEMM row counts independent of that choice.
            pad = x.shape[0]-token.numel() if fixed else 0
            values = F.pad(x[token], (0, 0, 0, pad))
            probs = F.pad(weights[token, slot, None], (0, 0, 0, pad))
            w1, w2 = fp4(get, stem+'w1'), fp4(get, stem+'w2')
            if hasattr(ref, 'expert_term'):
                down = ref.expert_term(values, probs, w1, w2)
            else:
                up = F.linear(values, w1)
                hidden = ref._routed_clamped_relu2(up, probs, clamp_value=16.)
                down = F.linear(hidden, w2)
            out[token, slot] = down[:token.numel()]
        if hasattr(ref, 'aggregate'):
            return ref.aggregate(out)
        return out.float().sum(1).to(x.dtype)

    def project(x):
        up = projection(x, get('routed_expert_up_proj.weight'))
        # Mistral combines the two BF16 updates in FP32 before writing.
        return up.float() if hasattr(ref, 'regions') else up

    return bind(ref, 'MoE', dim=3072, gate=gate, cp_mesh=None, experts=apply,
                fc1_latent_proj=partial(projection, weight=get('routed_expert_down_proj.weight')),
                fc2_norm=norm(get('routed_expert_norm.weight')),
                fc2_latent_proj=project)


def intervene_query(obj, row):
    """Change only position zero, Q channel 468 to a sequential FP32 dot."""
    project = obj.in_proj

    def apply(x):
        result = project(x)
        _, qkv, _, _ = result.split(obj.widths, -1)
        query = qkv.split(obj.conv_blocks, -1)[2]
        products = (x[0, 0].float()*row.float()).cpu().numpy()
        value = torch.tensor(np.cumsum(products, dtype=np.float32)[-1],
                             device=x.device).bfloat16()
        if query[0, 0, 468] == value:
            raise ValueError('query intervention had no effect')
        print('query intervention', query[0, 0, 468].item(), value.item(), flush=True)
        query[0, 0, 468] = value
        return result

    obj.in_proj = apply


def serial_linear(x, weight):
    if x.ndim == 2:
        return serial_linear(x[None], weight)[0]
    if x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError('incompatible short projection')
    weights = weight.float().cpu().numpy()
    ordered = np.empty((1, x.shape[1], len(weights)), dtype=np.float32)
    for pos, vector in enumerate(x[0].float().cpu().numpy()):
        for start in range(0, len(weights), 512):
            rows = slice(start, start+512)
            ordered[0, pos, rows] = dot(weights[rows], vector)
    return torch.from_numpy(ordered).to(x)


def serial_convolution(obj, x, rows):
    if rows is not None or x.ndim != 3 or x.shape[0] != 1:
        raise ValueError('only one unpadded sequence')
    taps = obj.conv1d.keywords['weight'].squeeze(1).float().cpu().numpy()
    if taps.shape != (x.shape[2], 4):
        raise ValueError('expected four taps per channel')
    history = np.pad(x[0].float().cpu().numpy(), ((3, 0), (0, 0)))
    pre = np.stack([dot(history[i:i+4].T, taps) for i in range(x.shape[1])])
    return torch.from_numpy(pre*device_profile().logistic(pre))[None].to(x).split(obj.conv_blocks, -1)


def intervene_qkv(obj):
    """Preserve Torch gate, beta and decay outputs and the packed row layout."""
    project = obj.in_proj
    weight = project.keywords['weight'].split(obj.widths, 0)[1]

    def apply(x):
        result = project(x)
        packed = result.split(obj.widths, -1)[1]
        replacement = serial_linear(x, weight)
        print('QKV differences', (packed != replacement).count_nonzero().item(), flush=True)
        packed.copy_(replacement)
        return result

    obj.in_proj = apply


def block(ref, read, i, streams, scaled, routes, fixed):
    serial = getattr(ref, 'serial_mixers', False) or (i < 2 and getattr(ref, 'serial_first', False))

    def get(name):
        return read(f'layers.{i}.'+name)

    def linear(stem):
        weight = get(stem+'.weight')
        if not scaled:
            return partial(F.linear, weight=weight)
        w = fp8(weight, get(stem+'.qscale_weight'))
        if serial:
            return lambda x: serial_linear(fp8(x), w)
        return lambda x: F.linear(fp8(x), w)

    def connection(branch):
        base = branch+'_connection.'
        return bind(ref, 'WideResidualConnection', retention_max_forget=0.1,
                    read_logit=get(base+'reader.read_logit'),
                    write_logit=get(base+'writer.write_logit'),
                    retention_logit=get(base+'writer.discount.retention_logit'))

    def mlp(prefix):
        if hasattr(ref, 'dense_activation'):
            up, down = linear(prefix+'w1'), linear(prefix+'w2')
            return lambda x: down(ref.dense_activation(up(x), 16.))
        return bind(ref, 'MLP', up_proj=linear(prefix+'w1'), down_proj=linear(prefix+'w2'),
                    compile_activation=False, clamp_value=16.)

    kind = PATTERN[i]
    if kind == '-':
        return bind(ref, 'Block', regions=getattr(ref, 'regions', None), input_layernorm=norm(get('ffn_norm.weight')),
                    residual_connection=connection('ffn'), mlp=mlp('ffn.ffn.'))(streams)
    if kind == '*' and hasattr(ref, 'sparse'):
        def mix(x, mask, rows):
            if mask is not None or rows is not None:
                raise ValueError('unpadded input only')
            return ref.sparse(get, linear, x)
    else:
        mix = attention(ref, linear) if kind == '*' else mixer(ref, get)
    if serial and kind == 'M':
        obj = mix.args[0]
        obj.in_proj = partial(serial_linear, weight=obj.in_proj.keywords['weight'])
        obj.out_proj = partial(serial_linear, weight=obj.out_proj.keywords['weight'])
        obj._convolve = partial(serial_convolution, obj)
    if i == 0 and getattr(ref, 'intervene', False):
        intervene_query(mix.args[0], get('attention.wq.weight')[468])
    if i == 0 and getattr(ref, 'intervene_qkv', False):
        intervene_qkv(mix.args[0])
    incoming = norm(get('attention_norm.weight'))
    if PATTERN[i+1] != 'E':
        return bind(ref, 'Block', regions=getattr(ref, 'regions', None), input_layernorm=incoming, mlp=None,
                    residual_connection=connection('attention'), is_mixer=True, mixer=mix)(streams)
    moe = experts(ref, get, routes, fixed)
    moe.shared_experts = mlp('shared_experts.')
    return bind(ref, 'ShortcutMoEBlock', regions=getattr(ref, 'regions', None), input_layernorm=incoming,
                is_attention=kind == '*', mixer=mix, self_attn=mix, moe=moe,
                shortcut_input_layernorm=norm(get('shortcut_moe_pre_norm.weight')),
                shortcut_read=bind(ref, 'WideResidualRead', logit=get('shortcut_moe_reader.read_logit')),
                mixer_residual_connection=connection('attention'),
                moe_residual_connection=connection('ffn'),
                pre_moe_layernorm=norm(get('ffn_norm.weight')))(streams)


def decode(ref, read, tokens, scaled=False, fixed=False):
    if not 1 <= len(tokens) <= len(TURN_TOKENS) or any(t < 0 or t >= 262144 for t in tokens):
        raise ValueError('invalid short control')
    blocks, routes = [], []

    def step(i, streams, mask, padding, rows):
        if getattr(ref, 'serial_mixers', False) and i % 10 == 0:
            print('serial layer', i, flush=True)
        result = block(ref, read, i, streams, scaled, routes, fixed)
        if not torch.isfinite(result).all():
            raise ValueError(f'nonfinite layer {i}')
        if PATTERN[i] == '-' or PATTERN[i+1] != '-':
            blocks.append(result[0].float())
        return result

    embedding = read('tok_embeddings.weight')
    model = bind(ref, 'TextModel', layers={i: partial(step, i) for i, c in enumerate(PATTERN)
                                           if c != 'E'}, regions=getattr(ref, 'regions', None),
                 config=SimpleNamespace(residual_in_fp32=False, wide_residual_num_streams=3),
                 embed_tokens=partial(F.embedding, weight=embedding),
                 residual_readout=bind(ref, 'WideResidualRead',
                                       logit=read('wide_residual_readout.read_logit')),
                 norm=norm(read('norm.weight')))
    hidden = model(torch.tensor([tokens], device=embedding.device))[0]
    logits = F.linear(hidden.float(), read('output.weight').float())
    if not torch.isfinite(logits).all() or len(blocks) != 40 or len(routes) != 28:
        raise ValueError('incomplete decoder capture')
    ids, details = zip(*routes, strict=True)
    results = logits, torch.stack(blocks, 1), torch.stack(ids, 1).int()
    if getattr(ref, 'router_detail', False):
        extra = torch.stack(details, 1)
        if extra.shape != (len(tokens), 28, 1034) or not torch.isfinite(extra).all():
            raise ValueError('invalid router capture')
        return (*results, extra)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'source', 'output'):
        parser.add_argument(name, type=Path)
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument('--literal', action='store_true', help='five unframed France prompt IDs')
    extent.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    parser.add_argument('--serial-recurrence', action='store_true',
                        help='replace FLA recurrence only with sequential FP32 reductions')
    parser.add_argument('--serial-route', action='store_true',
                        help='sequential FP32 router logits and latent down/up projections')
    parser.add_argument('--router-detail', action='store_true', help='save router operands and weights')
    parser.add_argument('--scaled', action='store_true', help='MXFP8 attention and feed projections')
    parser.add_argument('--device', action='store_true', help='guarded CUDA reference')
    parser.add_argument('--causal', action='store_true', help='perturb only the final token')
    parser.add_argument('--fixed', action='store_true', help='pad each expert to prompt rows')
    parser.add_argument('--rounded-read', action='store_true', help='BF16 read coefficients')
    parser.add_argument('--fp32-conv', action='store_true', help='round after SiLU')
    parser.add_argument('--mistral', type=Path, help='reviewed CUDA router and dense activation')
    parser.add_argument('--w4a8', action='store_true', help='Torch routed W4A8 diagnostic')
    parser.add_argument('--fla', action='store_true', help='Mistral fallback recurrence and gate')
    parser.add_argument('--sparse', action='store_true', help='FP8 cache and Triton sparse MQA')
    parser.add_argument('--wide', action='store_true', help='Mistral residual reads and writes')
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument('--serial-mixers', action='store_true',
                              help='sequential GDP and scaled projections across all blocks')
    intervention.add_argument('--serial-first', action='store_true',
                              help='sequential FP32 projections and taps in block zero')
    intervention.add_argument('--intervene-qkv', action='store_true',
                              help='sequential FP32 on the entire first QKV projection')
    intervention.add_argument('--intervene-query', action='store_true',
                        help='replace one disputed Q value in the mixed reference')
    args = parser.parse_args()
    if (args.turns or args.literal) and (args.intervene_query or args.intervene_qkv):
        parser.error('projection interventions require the original five inputs')
    if args.serial_recurrence and not args.serial_route:
        parser.error('serial recurrence requires --serial-route')
    if args.serial_route and not (args.serial_mixers and args.router_detail):
        parser.error('serial route requires --serial-mixers and --router-detail')
    if (args.serial_mixers or args.serial_first or args.intervene_query or args.intervene_qkv) and not all((
            args.w4a8, args.fla, args.sparse, args.wide,
            args.rounded_read, args.fp32_conv)):
        parser.error('query intervention requires the full mixed reference')
    if args.mistral and not (args.device and args.scaled and args.fixed and args.causal):
        parser.error('Mistral operators require --device --scaled --fixed --causal')
    if (args.w4a8 or args.fla or args.sparse or args.wide) and not args.mistral:
        parser.error('Mistral operator flags require --mistral')
    if args.device:
        uuid = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
        if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
            parser.error('launch through tools/run_cuda_smoke.py')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        print(torch.cuda.get_device_name(), flush=True)
    torch.set_num_threads(4)
    with torch.inference_mode():
        ref = methods(args.source, args.rounded_read, args.fp32_conv)
        ref.serial_route = args.serial_route
        ref.router_detail = args.router_detail
        names = ('logits.f32', 'blocks.f32', 'routes.i32')
        if args.router_detail:
            names += ('router.f32',)
        ref.serial_first = args.serial_first
        ref.serial_mixers = args.serial_mixers
        ref.intervene = args.intervene_query
        ref.intervene_qkv = args.intervene_qkv
        if args.mistral:
            from nano_mistral_boundaries import bind_ops
            bind_ops(ref, args.mistral, args.w4a8, args.wide)
            if args.fla:
                from nano_mistral_boundaries import bind_gdp
                bind_gdp(ref, args.mistral)
                if args.serial_recurrence:
                    from nano_mistral_boundaries import serial_recurrence
                    ref.gdp_recur = serial_recurrence
            if args.sparse:
                from nano_mistral_boundaries import bind_attention
                bind_attention(ref, args.mistral)
        read = checkpoint(args.root, 'cuda' if args.device else 'cpu')
        args.output.mkdir(mode=0o700)
        tokens = TURN_TOKENS if args.turns else (1, 42, 17, 42, 2047)
        if args.literal:
            tokens = LITERAL_TOKENS
        results = decode(ref, read, tokens, args.scaled, args.fixed)
        if args.causal:
            alternate = decode(ref, read, (*tokens[:-1], tokens[-1]+1), args.scaled, args.fixed)
            repeat = decode(ref, read, tokens, args.scaled, args.fixed)
            failed = False
            for name, x, y, z in zip(names, results, alternate, repeat,
                                     strict=True):
                changes = (x[:-1] != y[:-1]).nonzero()
                last = (x[-1] != y[-1]).count_nonzero().item()
                instability = (x != z).count_nonzero().item()
                print(name, 'prefix', len(changes), 'first', changes[:1].tolist(),
                      'last', last, 'repeat', instability, flush=True)
                failed |= bool(len(changes) or not last or instability)
            if failed:
                raise ValueError('causal or repeat control failed')
            print('causal control passed', flush=True)
        for name, result in zip(names, results, strict=True):
            with (args.output/name).open('xb') as stream:
                result.cpu().contiguous().numpy().tofile(stream)
        print('greedy', results[0].argmax(1).tolist())
