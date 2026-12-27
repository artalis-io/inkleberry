# SPDX-License-Identifier: Apache-2.0
"""Isolate NeMo read, RMS and convolution precision from weight reordering."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nano_compare_device import PATTERN
from nano_nemo_blocks import methods, mixer
from nano_nemo_text import checkpoint, norm
from nano_profile_delta import capture


def native_layout(v, k, q):
    def reorder(x):
        return x.unflatten(-1, (3, 24, -1)).transpose(-2, -3).flatten(-3)
    return torch.cat((q, reorder(k), reorder(v)), dim=-1)


def check(read, ref, rows):
    counts = {}

    def record(label, x, y):
        if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(label)
        d = (x.float()-y.float()).abs()
        n = d.count_nonzero().item()
        state = counts.setdefault(label, [0, 0, 0.])
        state[0] += d.numel()
        state[1] += n
        state[2] = max(state[2], d.max().item())
        if layer == 0:
            print('first', label, d[0, 0].count_nonzero().item(), d[0, 0].max().item())

    previous = None
    for layer, letter in enumerate(PATTERN):
        if letter not in 'M*':
            continue

        def get(name):
            return read(f'layers.{layer}.'+name)

        def field(name, at=layer):
            return torch.from_numpy(np.stack([rows[t, at][name] for t in range(5)]))[None]

        if previous is None:
            incoming = read('tok_embeddings.weight')[[1, 42, 17, 42, 2047]][None].repeat(1, 1, 3)
        else:
            incoming = field('streams', previous).bfloat16()
        previous = layer
        gains = get('attention_connection.reader.read_logit').float().sigmoid()
        rms = norm(get('attention_norm.weight'))
        mixed = ref.read_streams(incoming, gains)
        rounded = ref.read_streams(incoming, gains.bfloat16().float())
        record('mixed', mixed, rounded)
        record('full-read', rms(mixed), field('input'))
        record('rounded-read', rms(rounded), field('input'))
        if letter != 'M':
            continue
        obj = mixer(ref, get).args[0]
        x = field('input').bfloat16()
        gate, qkv, beta, decay = obj.in_proj(x).split(obj.widths, -1)
        original = native_layout(*qkv.split(obj.conv_blocks, -1))
        record('projection', original, field('projected'))
        # Exact layout checks against separate, unfused checkpoint matrices.
        def project(name):
            return F.linear(x, get('attention.w'+name+'.weight'))
        direct = torch.cat([project(k) for k in 'qkv'], -1)
        record('packed-vs-direct', original, direct)
        record('gate', gate, project('o_gate'))
        record('decay', decay, project('_decay'))
        record('beta', beta.unflatten(-1, (3, 24)).transpose(-1, -2).flatten(-2),
               project('_beta'))
        taps = obj.conv1d.keywords['weight']
        separate = torch.cat([get('attention.'+k+'_conv1d.weight') for k in 'qkv'])
        restored = native_layout(*taps.squeeze(1).T.split(obj.conv_blocks, -1)).T
        if not torch.equal(restored, separate):
            raise ValueError('convolution tap layout')
        # Force the same projection history even when linear reductions differ.
        q, k, v = field('projected').bfloat16().split((3072, 9216, 4608), -1)

        def pack(t):
            return t.unflatten(-1, (24, 3, -1)).transpose(-2, -3).flatten(-3)

        t = torch.cat([pack(v), pack(k), q], -1)
        record('conv-bf16', native_layout(*obj._convolve(t, None)), field('conv'))
        pre = F.conv1d(t.float().transpose(1, 2), taps.float(), groups=16896, padding=3)
        conv = F.silu(pre[..., :5]).transpose(1, 2).bfloat16()
        record('conv-fp32', native_layout(*conv.split(obj.conv_blocks, -1)), field('conv'))
    for label, totals in counts.items():
        print('total', label, *totals)
    if any(counts[label][1] for label in ('packed-vs-direct', 'gate', 'decay', 'beta')):
        raise ValueError('combined and separate projections disagree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'source', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        check(checkpoint(args.root), methods(args.source), capture(args.trace)[0])
