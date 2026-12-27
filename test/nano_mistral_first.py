# SPDX-License-Identifier: Apache-2.0
"""Locate discrepancies in the first block of the connected Mistral control."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from nano_mistral_boundaries import bind_ops, bind_gdp
from nano_nemo_blocks import methods, mixer
from nano_nemo_probe import native_layout
from nano_nemo_text import block, checkpoint, fp8, intervene_qkv
from nano_profile_delta import capture
from nano_ordered import dot, ordered_read
from nano_real import bf


def exact_dot(a, b):
    """Integer products in units of 2^-266, rounded once to nearest even BF16."""
    def units(x):
        n, d = float(x).as_integer_ratio()
        return (n << 133)//d

    total = sum(units(x)*units(y) for x, y in zip(a, b, strict=True))
    shift = max(133, abs(total).bit_length()-8)
    q, r = divmod(abs(total), 1 << shift)
    half = 1 << (shift-1)
    q += r > half or (r == half and q % 2 == 1)
    return math.ldexp(total, -266), math.ldexp(-q if total < 0 else q, shift-266)


def adjudicate(get, x, packed, rows):
    # Use original checkpoint rows, without the NeMo head/update permutations.
    original = torch.cat([get('attention.w'+k+'.weight') for k in 'qkv'])
    if original.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        raise ValueError('expected BF16 operands')
    weights = original.float().cpu().numpy()
    inputs = x[0].float().cpu().numpy()
    counts = dict(native=0, torch=0, neither=0)
    for pos, ref in enumerate(packed[0].float().cpu().numpy()):
        native = rows[pos, 0]['projected']
        replay = bf(dot(weights, inputs[pos]))
        np.testing.assert_array_equal(replay, native)
        for i in np.flatnonzero(native != ref):
            raw, rounded = exact_dot(weights[i], inputs[pos])
            if not any(counts.values()):
                print('first exact dot', pos, i, raw, 'nearest', rounded)
            counts['native' if native[i] == rounded else
                   'torch' if ref[i] == rounded else 'neither'] += 1
    print('nearest on disputed rows', counts, flush=True)


def gate_inputs(obj, get, rows):
    from nano_mistral_gdp import gate_steps

    normalize = obj.norm
    weights = get('attention.wo_gate.weight').float().cpu().numpy()
    gain = get('attention.o_norm.weight').float().cpu().numpy()
    native = [rows[pos, 0] for pos in range(5)]
    reads = np.stack([ordered_read(row) for row in native])
    gates = np.stack([bf(dot(weights, row['input'])) for row in native])
    target = np.stack([row['gated'] for row in native])

    def observe(vector, z):
        fixed_read = torch.from_numpy(reads)[None].to(vector)
        fixed_gate = torch.from_numpy(gates)[None].to(z)
        for pos, row in enumerate(native):
            # Validate the reconstruction against the joint rsqrt image.
            serial = gate_steps(reads[pos], fixed_gate[0, pos], gain)[1]
            np.testing.assert_array_equal(serial, row['gated'])

        def report(name, actual, expected):
            data = actual[0].float().cpu().numpy()
            if data.shape != expected.shape or not np.isfinite(data).all():
                raise ValueError(name)
            different = data != expected
            print(name, different.sum(axis=1).tolist(), 'first head position 1',
                  np.flatnonzero(different[1, :64]).tolist(), 'channel 50',
                  float(data[1, 50]), float(expected[1, 50]), flush=True)

        report('readout', vector, reads)
        report('gate projection', z, gates)
        report('fix readout', normalize(fixed_read, z), target)
        report('fix projection', normalize(vector, fixed_gate), target)
        report('fix both', normalize(fixed_read, fixed_gate), target)
        return normalize(vector, z)

    obj.norm = observe


def inspect(read, ref, expected, rows):
    def get(name):
        return read('layers.0.'+name)

    misses = []

    def compare(field, values):
        reference = values[0].float().cpu().numpy()
        native = np.stack([rows[pos, 0][field] for pos in range(5)])
        if reference.shape != native.shape or not np.isfinite(reference).all():
            raise ValueError(field)
        error = abs(reference.astype(np.float64)-native)
        indices = np.argwhere(error)
        first = []
        if len(indices):
            misses.append(field)
            p, i = indices[0]
            first = [int(p), int(i), float(reference[p, i]), float(native[p, i])]
        print(field, 'position0', int(np.count_nonzero(error[0])), 'all', len(indices),
              'max', float(error.max()), 'mean', float(error.mean()), 'first', first, flush=True)

    def inputs(x, name):
        return ref.regions.read_norm(x, read(name+'_connection.reader.read_logit'),
                                     read(name+'_norm.weight'))

    streams = read('tok_embeddings.weight')[[1, 42, 17, 42, 2047]][None].repeat(1, 1, 3)
    x = inputs(streams, 'layers.0.attention')
    compare('input', x)
    mix = mixer(ref, get)
    obj = mix.args[0]
    if ref.intervene_qkv:
        intervene_qkv(obj)
        gate_inputs(obj, get, rows)
    _, packed, _, _ = obj.in_proj(x).split(obj.widths, -1)
    qkv = native_layout(*packed.split(obj.conv_blocks, -1))
    compare('projected', qkv)
    adjudicate(get, x, qkv, rows)
    compare('conv', native_layout(*obj._convolve(packed, None)))
    project = obj.out_proj

    def observe(gated):
        compare('gated', gated)
        return project(gated)

    obj.out_proj = observe
    update = mix(x)
    compare('update', update)
    # Reuse the full unmodified block and validate the observer's projection.
    middle = block(ref, read, 0, streams, True, [], True)
    replay = ref.regions.write(streams, update, get('attention_connection.writer.write_logit'),
                               get('attention_connection.writer.discount.retention_logit'))
    if not torch.equal(middle, replay):
        raise ValueError('observation changed block output')
    compare('feed', inputs(middle, 'layers.1.ffn'))
    activate = ref.dense_activation

    observed = []

    def observe_activation(y, cap):
        result = activate(y, cap)
        compare('activation', result)
        observed.append(result)
        return result

    ref.dense_activation = observe_activation
    result = block(ref, read, 1, middle, True, [], True)
    np.testing.assert_array_equal(result[0].float().cpu().numpy(), expected)
    activation, = observed
    prefix = 'layers.1.ffn.ffn.w2.'
    weight = fp8(read(prefix+'weight'), read(prefix+'qscale_weight'))
    vector = fp8(activation)
    dense = torch.nn.functional.linear(vector, weight)
    compare('shared', dense)
    base = 'layers.1.ffn_connection.writer.'
    replay = ref.regions.write(middle, dense, read(base+'write_logit'),
                               read(base+'discount.retention_logit'))
    if not torch.equal(replay, result):
        raise ValueError('dense projection replay changed block output')
    if torch.equal(activation[0, 0].float().cpu(), torch.from_numpy(rows[0, 0]['activation'].copy())):
        native = rows[0, 0]['shared']
        other = dense[0, 0].float().cpu().numpy()
        v = vector[0, 0].float().cpu().numpy()
        for i in np.flatnonzero(native != other)[:10]:
            w = weight[int(i)].float().cpu().numpy()
            raw, rounded = exact_dot(w, v)
            print('dense row', i, 'exact', raw, 'nearest', rounded, 'native', float(native[i]),
                  'torch', float(other[i]), 'ordered', float(bf(dot(w, v))))
    compare('streams', result)
    if ref.intervene_qkv:
        def fixed(field):
            data = np.stack([rows[pos, 0][field] for pos in range(5)])
            return torch.from_numpy(data)[None].to(streams)

        # The trace stores the two updates but only the final streams.
        # Test both writes together, with the original embedding as input.
        first = ref.regions.write(streams, fixed('update'), get('attention_connection.writer.write_logit'),
                                  get('attention_connection.writer.discount.retention_logit'))
        final = ref.regions.write(first, fixed('shared'), read(base+'write_logit'),
                                  read(base+'discount.retention_logit'))
        print('fixed writes', flush=True)
        compare('streams', final)
    if misses:
        raise ValueError('first block discrepancies: '+', '.join(misses))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'shortcut', 'mistral', 'blocks', 'trace'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--intervene-qkv', action='store_true',
                        help='compare the sequential QKV counterfactual and its own saved blocks')
    args = parser.parse_args()
    uuid = os.environ.get('INKLEBERRY_TEST_GPU_UUID', '')
    if not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        parser.error('launch through tools/run_cuda_smoke.py')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with torch.inference_mode():
        ref = methods(args.shortcut, True, True)
        ref.intervene_qkv = args.intervene_qkv
        bind_ops(ref, args.mistral, True, True)
        bind_gdp(ref, args.mistral)
        blocks = np.fromfile(args.blocks, '<f4').reshape(5, 40, 9216)
        inspect(checkpoint(args.root, 'cuda'), ref, blocks[:, 0], capture(args.trace)[0])
