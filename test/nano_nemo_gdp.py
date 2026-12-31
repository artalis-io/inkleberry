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
from nano_real import TURN_TOKENS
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


def chunk_states(ref, q, k, v, log, beta):
    """Compare every output and each restored boundary against token stepping."""
    batch = ref['gated_delta_product_loop'](q, k, v, log, beta)
    length = q.shape[1]
    states = []
    for width in dict.fromkeys((1, 3, 4, 5, 16, length)):
        state = None
        for start in range(0, length, width):
            end = min(start+width, length)
            tokens, updates = slice(start, end), slice(3*start, 3*end)
            out, state = ref['_loop_with_state'](
                q[:, tokens], k[:, updates], v[:, updates], log[:, tokens], beta[:, updates],
                None, state)
            if not torch.equal(batch[:, tokens], out):
                raise ValueError(f'NeMo output changed in chunk [{start}, {end})')
            if width == 1:
                states.append(state.clone())
            elif not torch.equal(state, states[end-1]):
                raise ValueError(f'NeMo state changed at boundary {end} with width {width}')
    return batch, states


def restored_step(ref, q, k, v, log, beta, t, rows):
    """Use only the previous native bank. Never feed this result into the main replay."""
    if not 0 <= t < q.shape[1] or len(rows) != q.shape[1]:
        raise ValueError('invalid native history position')
    previous = None
    if t:
        previous = torch.tensor(rows[t-1]['state'], dtype=torch.float32).reshape(
            q.shape[0], q.shape[2], v.shape[-1], k.shape[-1])
        if not torch.isfinite(previous).all():
            raise ValueError('nonfinite native history')
    tokens, updates = slice(t, t+1), slice(3*t, 3*t+3)
    return ref['_loop_with_state'](
        q[:, tokens], k[:, updates], v[:, updates], log[:, tokens], beta[:, updates],
        None, previous)


def compare(read, ref, trace, *, turns=False, restore=False):
    length = len(TURN_TOKENS) if turns else 5
    blocks, digest = capture(trace, positions=length)
    print('trace', digest, 'torch', torch.__version__, flush=True)
    failed = False
    for layer, letter in enumerate(PATTERN):
        if letter != 'M':
            continue
        rows = [blocks[t, layer] for t in range(length)]

        def weight(name):
            return read(f'layers.{layer}.attention.'+name)

        def project(name):
            w = weight('w'+name+'.weight')
            return torch.tensor(np.stack([bf(ordered(w, r['input'].astype(np.float64)))
                                          for r in rows]), dtype=torch.bfloat16)

        def updates(t, width):
            return t.reshape(length, 24, 3, width).transpose(1, 2).reshape(1, 3*length, 24, width)

        conv = torch.tensor(np.stack([r['conv'] for r in rows]), dtype=torch.bfloat16)
        q, k, v = conv.split([3072, 9216, 4608], -1)
        q, k, v = q.reshape(1, length, 24, 128), updates(k, 128), updates(v, 64)
        beta = updates(project('_beta').float().sigmoid(), 1).squeeze(-1)
        decay = ref['Nemotron4GDPDecay'](24, None)
        decay.A_log.copy_(torch.tensor(weight('decay.A_log')))
        decay.dt_bias.copy_(torch.tensor(weight('decay.dt_bias')))
        log = decay(project('_decay')).unsqueeze(0)
        norm = ref['Nemotron4GatedRMSNorm'](1536, 64, 1e-5, torch.bfloat16)
        norm.weight.copy_(torch.tensor(weight('o_norm.weight')).reshape(-1))
        gate = project('o_gate')
        batch, states = chunk_states(ref, q, k, v, log, beta)
        for t, (row, state) in enumerate(zip(rows, states, strict=True)):
            gated = norm(batch[:, t].reshape(-1), gate[t]).float().numpy()
            diff = abs(state.numpy().ravel().astype(np.float64)-row['state'])
            errors = abs(gated-row['gated'])
            if not np.isfinite(diff).all() or not np.isfinite(errors).all():
                raise ValueError('nonfinite comparison')
            if restore:
                out, local = restored_step(ref, q, k, v, log, beta, t, rows)
                direct = abs(local.numpy().ravel().astype(np.float64)-row['state'])
                gate_error = abs(norm(out.reshape(-1), gate[t]).float().numpy()-row['gated'])
                if not np.isfinite(direct).all() or not np.isfinite(gate_error).all():
                    raise ValueError('nonfinite restored comparison')
                peak = int(diff.argmax())
                print('restored', t, layer, float(direct.max()), float(direct.mean()),
                      int(sum(direct > 2e-6)), int(sum(gate_error != 0)), float(gate_error.max()),
                      peak, float(direct[peak]), int(sum((diff > 2e-6) & (direct > 2e-6))),
                      int(sum((errors != 0) & (gate_error != 0))), flush=True)
                failed |= bool(np.any(direct > 2e-6) or np.any(gate_error != 0))
            failed |= bool(np.any(diff > 2e-6) or np.any(errors != 0))
            print(t, layer, float(diff.max()), float(diff.mean()), int(sum(diff > 2e-6)),
                  int(sum(errors != 0)), float(errors.max()), flush=True)
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('traces', nargs='+', type=Path)
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    parser.add_argument('--restore', action='store_true',
                        help='also isolate each step using the preceding native state')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        ref = reference(args.source)
        read = reader(args.root)
        failed = [compare(read, ref, trace, turns=args.turns, restore=args.restore) for trace in args.traces]
        if any(failed):
            raise SystemExit('NeMo GDP differential failed')
