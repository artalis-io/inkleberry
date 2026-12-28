# SPDX-License-Identifier: Apache-2.0
"""Optional offline real-weight diagnostic. Keep private binary traces in memory."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from mistral_inventory import inventory


# Mistral Common v15, "The capital of France is", no BOS or EOS.
LITERAL_TOKENS = (2599, 9056, 1398, 10188, 1460)

# Low-effort conversation verified separately against the Tekken adapter.
TURN_TOKENS = (1, 17, 25415, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
               2358, 23665, 37, 3, 1091, 213975, 1093, 4, 25415, 2, 3, 25415, 4)


def bf(x):
    # Round independently by scaling to the local BF16 spacing.
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    spacing = np.ldexp(1., np.maximum(np.frexp(x)[1]-8, -133))
    return np.rint(x/spacing)*spacing


def sigmoid(x):
    return 0.5*(1+np.tanh(x*0.5))


def tensor_reader(root):
    locations = {}
    report = inventory(root, full=True, locations=locations)
    print(report['revision'], report['tensor_count'], 'verified', flush=True)

    def read(key):
        name, offset, dtype, shape = locations[key]
        data = np.memmap(root/name, {'BF16': '<u2', 'F32': '<f4', 'U8': 'u1'}[dtype],
                         mode='r', offset=offset, shape=shape)
        if dtype == 'BF16':
            return (data.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return data.astype(np.float64) if dtype == 'F32' else data

    return read


def mxfp4(read, name):
    raw = read(name+'.weight')
    scales = read(name+'.weight_scale')
    if np.any(scales == 255):
        raise ValueError('reserved E8M0 scale')
    codes = np.stack((raw % 16, raw // 16), axis=-1).reshape(len(raw), -1, 32)
    exponent = (codes // 2) % 4
    fraction = (codes % 2)*0.5
    mag = np.where(exponent == 0, fraction, np.exp2(exponent.astype(int)-1)*(1+fraction))
    return np.ldexp(np.where(codes < 8, mag, -mag),
                    scales.astype(int)[:, :, None]-127).reshape(len(raw), -1)


class Trace:
    def __init__(self, data):
        # File-backed comparisons borrow an open binary reader for the
        # duration of the check. Byte captures retain the old in-memory path.
        self.stream = data if isinstance(data, io.BufferedReader) else io.BytesIO(data)
        self.results = {}

    def take(self, *shape, dtype='=f4'):
        n = int(np.prod(shape))
        return np.frombuffer(self.stream.read(n*4), dtype=dtype).reshape(shape).astype(np.float64)

    def check(self, key, actual, expected, limit=0):
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(key)
        err = abs(actual-expected)
        rel = err / np.maximum(abs(expected), 1e-12)
        failed = err > limit
        self.results[key] = dict(count=int(err.size), max_abs=float(err.max()),
                                 mean_abs=float(err.mean()), max_rel=float(rel.max()),
                                 misses=int(failed.sum()))
        if failed.any():
            self.results[key]['first'] = int(failed.argmax())

    def finish(self):
        if self.stream.read(1):
            raise ValueError('unexpected trace suffix')
        print(json.dumps(self.results, sort_keys=True))
        if any(result['misses'] for result in self.results.values()):
            raise ValueError('real-weight comparison failed')


class Recording(Trace):
    """Preserve the comparator and record only the independently propagated side."""

    def __init__(self, data, destination):
        super().__init__(data)
        self.destination = destination

    def check(self, key, actual, expected, limit=0):
        super().check(key, actual, expected, limit)
        field = key.split('.')[-1]
        if field != 'top':
            dtype = '=u4' if field in ('ids', 'selected') else '=f4'
            expected.astype(dtype).tofile(self.destination)


def gdp(read, trace):
    def weight(key):
        return read('layers.0.attention.'+key)

    channels = [0, 31, 32, 1536, 3071, 0]
    taps = np.vstack([weight(x+'_conv1d.weight') for x in 'qkv'])
    projections = np.vstack([weight('w'+x+'.weight')[:, channels] for x in 'qkv'])
    decay = weight('w_decay.weight')[:, channels]+weight('decay.dt_bias')[:, None]
    factors = np.exp(-np.exp(weight('decay.A_log')[:, None])*np.logaddexp(0., decay))
    beta = sigmoid(weight('w_beta.weight')[:, channels]).reshape(24, 3, -1)
    z = weight('wo_gate.weight')[:, channels]
    gain = weight('o_norm.weight')
    out = weight('wo.weight')
    for t in range(len(channels)):
        if t in (0, 5):
            history = np.zeros_like(taps)
            state = np.zeros((24, 64, 128))
        label = f'gdp.{t}.'
        trace.check(label+'input', trace.take(16896), projections[:, t])
        history = np.column_stack((history[:, 1:], projections[:, t]))
        pre = (history*taps).sum(axis=1)
        conv = trace.take(16896)
        # Compare nonlinear BF16 boundaries within one rounding bin. Isolate
        # subsequent arithmetic using the recorded boundary, never the state.
        ref = pre*sigmoid(pre)
        trace.check(label+'conv', conv, ref, abs(ref)/256+1e-12)
        q, k, v = np.split(conv, [3072, 12288])
        q = q.reshape(24, 128)
        k = k.reshape(24, 3, 128)
        v = v.reshape(24, 3, 64)
        q = q/np.sqrt((q*q).sum(axis=-1, keepdims=True)+1e-6)
        k = k/np.sqrt((k*k).sum(axis=-1, keepdims=True)+1e-6)
        state *= factors[:, t, None, None]
        for j in range(3):
            key = k[:, j, :]
            b = beta[:, j, t, None, None]
            transition = np.eye(128)-b*key[:, :, None]*key[:, None, :]
            state = state @ transition+b*v[:, j, :, None]*key[:, None, :]
        trace.check(label+'state', trace.take(24, 64, 128), state, 2e-6)
        y = bf((state @ q[:, :, None]).ravel()/np.sqrt(128))
        u = (y*z[:, t]*sigmoid(z[:, t])).reshape(24, 64)
        norm = np.sqrt((u*u).mean(axis=1, keepdims=True)+1e-5)
        gated = trace.take(1536)
        value = (u/norm).ravel()*gain
        trace.check(label+'gate', gated, value, abs(value)/256+1e-10)
        # Explicit FP32 prefix sums match the no-contraction dot profile.
        ordered = np.cumsum(out*gated, axis=1, dtype=np.float32)[:, -1]
        trace.check(label+'output', trace.take(3072), bf(ordered))


def experts(read, trace):
    x = (np.arange(3072) % 17-8)/8
    for name, n, key in [('gate', 512, 'logits'), ('routed_expert_down_proj', 768, 'latent')]:
        matrix = read('layers.5.'+name+'.weight')
        actual = trace.take(n)
        trace.check(key, actual, np.cumsum(matrix*x, axis=1, dtype=np.float32)[:, -1])
    logits = read('layers.5.gate.weight') @ x
    latent = read('layers.5.routed_expert_down_proj.weight') @ x
    scores = sigmoid(logits)
    ranks = scores+read('layers.5.router_biases')
    order = np.argsort(-ranks, kind='stable')
    print('cutoff margin', float(ranks[order[9]]-ranks[order[10]]))
    ids = order[:10]
    trace.check('expert.ids', trace.take(10, dtype='=u4'), ids)
    weights = 3.16*scores[ids]/scores[ids].sum()
    trace.check('expert.weights', trace.take(10), weights, 2e-7)
    values = []
    for i in ids:
        base = f'layers.5.experts.{i}.'
        hidden = np.maximum(0., 16*np.tanh((mxfp4(read, base+'w1') @ latent)/16))**2
        values.append(mxfp4(read, base+'w2') @ hidden)
    values = np.stack(values)
    total = weights @ values
    trace.check('expert.individual', trace.take(10, 768), values, 2e-6*np.maximum(1, abs(values)))
    trace.check('expert.sum', trace.take(768), total, 2e-6*np.maximum(1, abs(total)))


def fp8(values, scales):
    # Independent nearest-neighbour search over the finite E4M3FN codebook.
    mantissa, _ = np.frexp(scales)
    if np.any(mantissa != 0.5):
        raise ValueError('invalid scale')
    codes = np.arange(127)
    grid = np.where(codes < 8, codes/512, (1+(codes % 8)/8)*np.exp2(codes//8-7))
    midpoints = (grid[1:]+grid[:-1])/2
    raw = abs(values/scales)
    left = np.searchsorted(midpoints, raw)
    right = np.searchsorted(midpoints, raw, side='right')
    return np.copysign(grid[np.where(left % 2, right, left)]*scales, values)


def sparse(read, trace):
    def columns(name, count=1, scaled=True):
        base = 'layers.5.attention.'+name
        first = 2048 if count == 1 else 0
        data = read(base+'.weight')[:, first:first+count]
        if scaled:
            scale = read(base+'.qscale_weight')[:, np.arange(first, first+count)//32]
            data = fp8(data, scale)
        trace.check('dsa.'+name, trace.take(*data.T.shape), data.T)
        return data.T

    keys = columns('wk', 2049)
    values = columns('wv', 2049)
    index_keys = columns('indexer.wk', 2049, False)
    q = columns('wq').reshape(16, 256)
    iq = columns('indexer.wq_b').reshape(4, 128)
    coeff = columns('indexer.weights_proj', scaled=False).ravel()
    # Test ordered FP32 decisions, reporting FP64 disagreements separately.
    dots = np.cumsum(index_keys[:, None, :]*iq, axis=-1, dtype=np.float32)[:, :, -1]
    terms = np.maximum(0, dots)*coeff.astype(np.float32)
    scores = np.cumsum(terms, axis=1, dtype=np.float32)[:, -1]/np.sqrt(np.float32(512))
    ids = np.argsort(-scores, kind='stable')[:2048]
    trace.check('dsa.ids', trace.take(2048, dtype='=u4'), ids)
    ref = np.maximum(0, index_keys @ iq.T) @ coeff
    ref_ids = np.argsort(-ref, kind='stable')[:2048]
    print('FP64 index overlap', len(set(ids) & set(ref_ids)), 'ordered', int((ids == ref_ids).sum()))
    logits = q @ keys[ids].T/16
    mass = np.exp(logits-logits.max(axis=1, keepdims=True))
    expected = (mass/mass.sum(axis=1, keepdims=True)) @ values[ids]
    trace.check('dsa.output', trace.take(16, 256), expected, 5e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('driver', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    read = tensor_reader(args.checkpoint)
    trace = Trace(subprocess.check_output([args.driver.resolve(), args.checkpoint]))
    gdp(read, trace)
    experts(read, trace)
    sparse(read, trace)
    trace.finish()


if __name__ == '__main__':
    main()
