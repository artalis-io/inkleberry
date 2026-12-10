#!/usr/bin/env python3
"""Diagnose paired complete-encoder operators; never changes promotion budgets."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import hashlib
import json
from pathlib import Path
from vision_block_reference import load_reference, STAGES

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['transformers-source', 'checkpoint', 'v0', 'reference', 'native', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('preserve existing operator diagnosis')
    torch, np, model, rotary, rotate, attention, environment, _, _ = load_reference(
        a.transformers_source, a.checkpoint, a.v0, full=True)
    from transformers.vision_utils import get_vision_position_ids
    reference = json.loads((a.reference / 'reference.json').read_text())
    policy = json.loads((ROOT / 'test/fixtures/vision-encoder-policy.json').read_text())
    report = dict(format_version=1, scope='paired operator diagnosis, not complete qualification',
                  environment=environment, files={}, results=[])

    def read(path, width):
        raw = path.read_bytes()
        report['files'][str(path)] = hashlib.sha256(raw).hexdigest()
        if len(raw) % (width * 2):
            raise ValueError('bad operator shape')
        x = torch.from_numpy(np.frombuffer(raw, dtype='<u2').copy()).view(torch.bfloat16).reshape(-1, width)
        if not torch.isfinite(x).all():
            raise ValueError('nonfinite operator capture')
        return x

    def compare(x, y):
        x = x.double(); y = y.double(); delta = x - y
        return dict(relative_rmse=float(torch.sqrt(torch.sum(delta * delta) /
                    torch.clamp(torch.sum(y * y), min=1e-30))),
                    differing=int(torch.count_nonzero(delta)), count=x.numel(),
                    maximum_absolute_error=float(delta.abs().max()))

    with torch.inference_mode():
        for case in [0, 2, 7, 12]:
            w, h, _ = policy['cases'][case]
            rows, cols = (h + 39) // 40, (w + 39) // 40
            n = rows * cols * 4 + 1
            grid = torch.tensor([[1, rows * 2, cols * 2]], dtype=torch.long)
            ids = get_vision_position_ids(grid, 2)
            ids = torch.cat([torch.zeros((1, 2), dtype=torch.long), ids + 1])
            cos, sin = rotary(torch.zeros(1, dtype=torch.bfloat16), ids)
            cu = torch.tensor([0, n], dtype=torch.int32)
            for i in (range(23) if case in [0, 2] else [0, 1, 11, 22]):
                x = {name: read(a.native / ('operators-' + str(case)) /
                     f'case-{case:02}-layer-{i:02}-buffer-{j:02}.bf16',
                     4096 if name in ['up', 'activated'] else 1024)
                     for j, name in enumerate(STAGES)}
                if any(value.shape[0] != n for value in x.values()):
                    raise ValueError('wrong operator position count')
                name = f'case-{case:02}-stage-{i:02}.bf16'
                raw = (a.reference / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != reference['files'][name]:
                    raise ValueError('tampered CPU boundary')
                if raw != x['input'].contiguous().view(torch.uint16).numpy().astype('<u2').tobytes():
                    raise ValueError('operator probe did not start at the pinned CPU boundary')
                layer = model.layers[i]
                y = dict(input=x['input'], norm1=layer.layernorm_before(x['input']),
                         norm2=layer.layernorm_after(x['residual']))
                linears = [('q', layer.self_attn.q_proj, 'norm1'),
                           ('k', layer.self_attn.k_proj, 'norm1'),
                           ('v', layer.self_attn.v_proj, 'norm1'),
                           ('projected', layer.self_attn.out_proj, 'context'),
                           ('up', layer.mlp.fc1, 'norm2'),
                           ('down', layer.mlp.fc2, 'activated')]
                for name, module, source in linears:
                    y[name] = module(x[source])
                qr, kr = rotate(x['q'].reshape(n, 16, 64), x['k'].reshape(n, 16, 64), cos, sin)
                y['q_rotated'] = qr.reshape(n, 1024); y['k_rotated'] = kr.reshape(n, 1024)
                q, k, v = [x[key].reshape(n, 16, 64).transpose(0, 1).unsqueeze(0)
                           for key in ['q_rotated', 'k_rotated', 'v']]
                y['context'] = attention(layer.self_attn, q, k, v, None,
                                         scaling=0.125, dropout=0.0)[0].reshape(n, 1024)
                y['residual'] = x['input'] + layer.lambda_1 * x['projected']
                y['activated'] = layer.mlp.activation_fn(x['up'])
                y['output'] = x['residual'] + layer.lambda_2 * x['down']
                entry = dict(case=case, layer=i, operators={key: compare(x[key], y[key]) for key in STAGES}, projections=[])
                for name, module, source in linears:
                    different = torch.nonzero(x[name] != y[name], as_tuple=True)
                    # Dot only differing rows/elements; avoids a full FP64 GEMM.
                    a_values = x[name][different].double(); b_values = y[name][different].double()
                    if len(a_values):
                        exact = torch.empty_like(a_values)
                        for first in range(0, len(a_values), 256):
                            rows = different[0][first:first + 256]
                            columns = different[1][first:first + 256]
                            exact[first:first + 256] = torch.sum(x[source][rows].double() *
                                module.weight[columns].double(), dim=1) + module.bias[columns].double()
                        ae = (a_values - exact).abs(); be = (b_values - exact).abs()
                        entry['projections'].append(dict(operator=name, differing=len(a_values),
                            native_closer=int(torch.count_nonzero(ae < be)),
                            reference_closer=int(torch.count_nonzero(be < ae)),
                            equal_error=int(torch.count_nonzero(ae == be)), examples=[dict(
                                row=int(different[0][j]), channel=int(different[1][j]),
                                native=float(a_values[j]), reference=float(b_values[j]),
                                fp64=float(exact[j])) for j in range(min(3, len(a_values)))]))
                report['results'].append(entry)
                print('paired operators evaluated', case, i, flush=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
