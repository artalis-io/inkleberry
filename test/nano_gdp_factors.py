# SPDX-License-Identifier: Apache-2.0
"""Offline factorial GDP state diagnostic on a fixed conversation layer."""
import argparse
from pathlib import Path

import numpy as np
import torch

from nano_compare_device import PATTERN
from nano_connected import bf, ordered, reader
from nano_nemo_gdp import chunk_states, reference
from nano_ordered import device_math, device_profile, dot
from nano_profile_delta import capture
from nano_real import TURN_TOKENS, sigmoid


def advance(bank, keys, values, rate, beta, parallel):
    state = bank*rate[:, None, None]
    for j in range(3):
        key = keys[j, :, None, :]
        if parallel:
            # Match NeMo's internal contiguous [head,key,value] reduction.
            product = np.ascontiguousarray((state*key).swapaxes(-1, -2))
            prediction = torch.from_numpy(product).sum(-2).numpy()
        elif state.dtype == np.float64:
            prediction = (state*key).sum(-1)
        else:
            prediction = dot(state, key)
        change = (values[j]-prediction)*beta[j, :, None]
        state += change[:, :, None]*key
    return state


def sweep(keys, values, rates, betas, native, nemo, wide, local):
    """Bits 1,2,4,8 switch keys, prediction reduction, decay and beta to NeMo."""
    if not all(np.isfinite(a).all() for a in (*keys, values, *rates, *betas, native, nemo, wide, local)):
        raise ValueError('nonfinite GDP input')
    reports = []
    for mask in range(16):
        k, r, b = keys[mask & 1], rates[(mask >> 2) & 1], betas[mask >> 3]
        bank = np.zeros_like(native[0])
        trajectory, restored = [], []
        for i in range(len(native)):
            prev = native[i-1] if i else np.zeros_like(bank)
            args = k[i], values[i], r[i], b[i], bool(mask & 2)
            bank = advance(bank, *args)
            trajectory.append(bank)
            restored.append(advance(prev, *args))
        trace = np.stack(trajectory)
        if mask == 15:
            np.testing.assert_array_equal(np.stack(restored), local)
        if not mask or mask == 15:
            np.testing.assert_array_equal(trace, nemo if mask else native, err_msg=f"mask {mask}")
        errors = [abs(result.astype(np.float64)-target) for result, target in
                  ((trace, native), (np.stack(restored), native), (trace, wide))]
        if not all(np.isfinite(e).all() for e in errors):
            raise ValueError('nonfinite GDP state')
        reports.append([(int((e > 2e-6).sum()), float(e.max()), float(e.mean())) for e in errors])
    return reports


def compare(read, ref, rows):
    length = len(rows)
    def project(name):
        w = read('w'+name+'.weight')
        return np.stack([bf(ordered(w, r['input'].astype(np.float64))) for r in rows])

    conv = torch.tensor(np.stack([r['conv'] for r in rows]), dtype=torch.bfloat16)
    q, k, v = conv.split([3072, 9216, 4608], -1)
    q = q.reshape(1, length, 24, 128)
    def updates(x, width):
        return x.reshape(length, 24, 3, width).transpose(1, 2).reshape(1, 3*length, 24, width)

    k, v = updates(k, 128), updates(v, 64)
    logits = updates(torch.tensor(project('_beta')), 1).squeeze(-1)
    beta = logits.float().sigmoid()
    decay = ref['Nemotron4GDPDecay'](24, None)
    a, bias = read('decay.A_log'), read('decay.dt_bias')
    decay.A_log.copy_(torch.tensor(a))
    decay.dt_bias.copy_(torch.tensor(bias))
    raw = project('_decay')
    log = decay(torch.tensor(raw, dtype=torch.bfloat16)).unsqueeze(0)
    _, states = chunk_states(ref, q, k, v, log, beta)
    nemo = torch.cat(states).numpy()
    native = np.stack([r['state'] for r in rows]).reshape(nemo.shape)
    # Preserve the physical layout of the zero-initialized reference bank.
    # A contiguous external value-major bank changes the CPU reduction order.
    local = []
    for t in range(length):
        prev = None
        if t:
            prev = torch.tensor(native[t-1:t]).transpose(-1, -2).contiguous().transpose(-1, -2)
        u = slice(3*t, 3*t+3)
        _, bank = ref['_loop_with_state'](q[:, t:t+1], k[:, u], v[:, u], log[:, t:t+1],
                                          beta[:, u], None, prev)
        local.append(bank[0].numpy())
    keys = k.float().numpy().reshape(length, 3, 24, 128)
    values = v.float().numpy().reshape(length, 3, 24, 64)
    unit = keys*(1/np.sqrt(dot(keys, keys)+np.float32(1e-6)))[..., None]
    other = ref['_l2_normalize'](k.transpose(1, 2).float()).transpose(1, 2)
    x = (raw+bias).astype(np.float32)
    exp = device_math('expf')
    rate = exp(-exp(a)*(np.maximum(0, x)+device_math('log1pf')(exp(-abs(x)))))
    weights = device_profile().logistic(logits.numpy()).reshape(length, 3, 24)
    precise = keys.astype(np.float64)
    precise /= np.sqrt((precise*precise).sum(-1, keepdims=True)+1e-6)
    rates = np.exp(-np.exp(a)*np.logaddexp(0., raw+bias))
    betas = sigmoid(logits.numpy()).reshape(weights.shape)
    bank = np.zeros_like(native[0], dtype=np.float64)
    wide = []
    for i in range(length):
        bank = advance(bank, precise[i], values[i], rates[i], betas[i], False)
        wide.append(bank)
    return sweep((unit, other.numpy().reshape(keys.shape)), values,
                 (rate, log.exp().numpy()[0]), (weights, beta.numpy().reshape(weights.shape)),
                 native, nemo, np.stack(wide), np.stack(local))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('layer', type=int)
    args = parser.parse_args()
    if not 0 <= args.layer < len(PATTERN) or PATTERN[args.layer] != 'M':
        parser.error('expected GDP sublayer')
    torch.set_num_threads(1)
    with torch.inference_mode():
        blocks, digest = capture(args.trace, positions=len(TURN_TOKENS))
        print(digest, torch.__version__)
        lookup = reader(args.root)
        results = compare(lambda key: lookup(f'layers.{args.layer}.attention.'+key),
                          reference(args.source),
                          [blocks[i, args.layer] for i in range(len(TURN_TOKENS))])
        for mask, report in enumerate(results):
            print(mask, *report)
