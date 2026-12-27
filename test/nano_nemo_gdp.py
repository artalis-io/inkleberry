# SPDX-License-Identifier: Apache-2.0
"""Optional CPU comparison with the reviewed NVIDIA NeMo Automodel GDP functions.
External Apache-2.0 source stays outside this tree. See docs/design/nano-port.md.
"""
import argparse
import ast
import hashlib
from pathlib import Path

import numpy as np
import torch

from nano_connected import bf, ordered, reader
from nano_profile_delta import capture
from nano_compare_device import PATTERN

DIGEST = 'f8220455d4584e67e7eafdde797c7e3728ff05ed44ac01cf4848a9bc067922bc'


def reference(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError('unreviewed NeMo source')
    # Avoid module initialization, optional accelerator imports and distributed setup.
    tree = ast.parse(source)
    keep = {'_l2_normalize', '_loop_with_state', 'gated_delta_product_loop',
            'Nemotron4GatedRMSNorm', 'Nemotron4GDPDecay'}
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in keep]
    if len(tree.body) != len(keep):
        raise ValueError('incomplete NeMo definitions')
    env = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, _L2_EPS=1e-6,
               _LOOP_AUTOGRAD_LIMIT_BYTES=8*2**30)
    exec(compile(tree, str(path), 'exec'), env)
    return env


def compare(read, ref, trace):
    blocks, digest = capture(trace)
    print('trace', digest, 'torch', torch.__version__, flush=True)
    for layer, letter in enumerate(PATTERN):
        if letter != 'M':
            continue
        rows = [blocks[t, layer] for t in range(5)]

        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        def project(name):
            w = weight('w'+name+'.weight')
            return torch.tensor(np.stack([bf(ordered(w, r['input'].astype(np.float64)))
                                          for r in rows]), dtype=torch.bfloat16)

        def updates(t, width):
            return t.reshape(5, 24, 3, width).transpose(1, 2).reshape(1, 15, 24, width)

        conv = torch.tensor(np.stack([r['conv'] for r in rows]), dtype=torch.bfloat16)
        q, k, v = conv.split([3072, 9216, 4608], -1)
        q, k, v = q.reshape(1, 5, 24, 128), updates(k, 128), updates(v, 64)
        beta = updates(project('_beta').float().sigmoid(), 1).squeeze(-1)
        decay = ref['Nemotron4GDPDecay'](24, None)
        decay.A_log.copy_(torch.tensor(weight('decay.A_log')))
        decay.dt_bias.copy_(torch.tensor(weight('decay.dt_bias')))
        log = decay(project('_decay')).unsqueeze(0)
        norm = ref['Nemotron4GatedRMSNorm'](1536, 64, 1e-5, torch.bfloat16)
        norm.weight.copy_(torch.tensor(weight('o_norm.weight')).reshape(-1))
        gate = project('o_gate')
        batch = ref['gated_delta_product_loop'](q, k, v, log, beta)
        state = None
        for t, row in enumerate(rows):
            token = slice(t, t+1)
            steps = slice(3*t, 3*t+3)
            out, state = ref['_loop_with_state'](q[:, token], k[:, steps], v[:, steps],
                                                  log[:, token], beta[:, steps], None, state)
            if not torch.equal(batch[:, token], out):
                raise ValueError('NeMo one-step and batch outputs disagree')
            gated = norm(out.reshape(-1), gate[t]).float().numpy()
            diff = abs(state.numpy().ravel().astype(np.float64)-row['state'])
            errors = abs(gated-row['gated'])
            if not np.isfinite(diff).all() or not np.isfinite(errors).all():
                raise ValueError('nonfinite comparison')
            print(t, layer, float(diff.max()), float(diff.mean()), int(sum(diff > 2e-6)),
                  int(sum(errors != 0)), float(errors.max()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('traces', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        ref = reference(args.source)
        read = reader(args.root)
        for trace in args.traces:
            compare(read, ref, trace)
