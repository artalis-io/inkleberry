# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-backed scalar lane differential. No inference runtime imports."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from nano_real import TURN_TOKENS, Trace, bf, fp8, inventory, mxfp4, sigmoid


def reader(root):
    locations = {}
    report = inventory(root, full=True, locations=locations)
    print(report['revision'], report['tensor_count'], flush=True)

    def read(key, rows=slice(None)):
        path, offset, dtype, shape = locations[key]
        array = np.memmap(root/path, {'BF16': '<u2', 'F32': '<f4', 'U8': 'u1'}[dtype],
                          mode='r', offset=offset, shape=shape)[rows]
        if dtype == 'BF16':
            return (array.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return array.astype(np.float64) if dtype == 'F32' else array

    return read


def ordered(w, x):
    return np.cumsum(w*x, axis=-1, dtype=np.float32)[..., -1].astype(np.float64)


def dynamic(x, group=32, floor=0):
    blocks = x.reshape(-1, group)
    peak = np.maximum(abs(blocks).max(axis=1, keepdims=True), floor)
    divisor = np.exp2(np.ceil(np.log2(np.where(peak == 0, 448, peak)/448)))
    return fp8(blocks, divisor).reshape(x.shape)


def scaled(read, name, x):
    matrix = read(name+'.weight')
    scales = read(name+'.qscale_weight')
    vector = dynamic(x)
    out = []
    for i in range(0, len(matrix), 256):
        block = matrix[i:i+256]
        weights = fp8(block.reshape(-1, 32), scales[i:i+256].reshape(-1, 1))
        out.append(ordered(weights.reshape(block.shape), vector))
    return bf(np.concatenate(out))


def norm(x, gain):
    mean = np.cumsum(x*x, dtype=np.float32)[-1]/np.float32(x.size)
    factor = np.float32(1)/np.sqrt(mean+np.float32(1e-5))
    return bf((x*factor).astype(np.float32)*gain)


def pairwise_norm(x, gain):
    # Zero pad to a complete tree. The CUDA control uses a binary carry.
    width = x.size
    tree = np.pad(np.square(x, dtype=np.float32), (0, (1 << (width-1).bit_length())-width))
    while tree.size > 1:
        tree = tree[::2]+tree[1::2]
    mean = tree[0]/np.float32(width)
    factor = np.float32(1)/np.sqrt(mean+np.float32(1e-5))
    return bf((x*factor).astype(np.float32)*gain)


def mix(streams, params):
    weights = bf(sigmoid(params))
    return bf(np.cumsum(weights[:, None]*streams, axis=0, dtype=np.float32)[-1])


def receive(read, name, streams, rms=norm):
    return rms(mix(streams, read(name+'_connection.reader.read_logit')),
                read(name+'_norm.weight'))


def write(read, name, streams, update):
    base = name+'_connection.writer.'
    gain = (2*sigmoid(read(base+'write_logit'))).astype(np.float32)
    keep = (1-0.1*sigmoid(-read(base+'discount.retention_logit'))).astype(np.float32)
    return bf((streams*keep[:, None]).astype(np.float32)+gain[:, None]*update)


def recurrence(read, check, x, history, scalar, wide=False, carry=False):
    def weight(name):
        return read('attention.'+name)

    def project(name):
        return bf(ordered(weight('w'+name+'.weight'), x))

    projected = check('projection', np.concatenate([project(i) for i in 'qkv']))
    taps = np.vstack([weight(i+'_conv1d.weight') for i in 'qkv'])
    history.append(projected)
    del history[:-4]
    pre = np.sum(np.stack(history, axis=1)*taps[:, -len(history):], axis=1)
    raw = pre*sigmoid(pre)
    if carry:
        conv = check('conv', bf(raw))
    elif scalar:
        z = ordered(np.stack(history, axis=1), taps[:, -len(history):])
        conv = check('conv', bf(z*scalar.logistic(z)))
    else:
        conv = check('conv', raw, abs(raw)/256+1e-12)
    q, k, v = np.split(conv, [3072, 12288])

    def unit(a):
        return a/np.sqrt(np.sum(a*a, axis=-1, keepdims=True)+1e-6)

    q = unit(q.reshape(24, 128))
    k = unit(k.reshape(24, 3, 128))
    v = v.reshape(24, 3, 64)
    beta = sigmoid(project('_beta')).reshape(24, 3)
    decay = project('_decay')+weight('decay.dt_bias')
    factor = np.exp(-np.exp(weight('decay.A_log'))*np.logaddexp(0., decay))
    state = history.state*factor[:, None, None]
    for j in range(3):
        key = k[:, j, :]
        b = beta[:, j, None, None]
        transform = np.eye(128)-b*key[:, :, None]*key[:, None, :]
        state = state @ transform+b*v[:, j, :, None]*key[:, None, :]
    # All observers see FP32. Only the original wide image reads that
    # rounded projection back as the next recurrent input.
    observed = state.astype(np.float32).astype(np.float64)
    history.state = observed if wide and not carry else state
    if scalar and not wide:
        exact, gate = scalar.gated(conv, project, weight, history)
        check('state', exact)
        return bf(ordered(weight('wo.weight'), check('gated', gate)))
    if wide:
        check('state', observed)
    else:
        check('state', state, 2e-6)
    y = bf((state @ q[:, :, None]).ravel()/np.sqrt(128))
    z = project('o_gate')
    value = (y*z*sigmoid(z)).reshape(24, 64)
    value /= np.sqrt((value*value).mean(axis=1, keepdims=True)+1e-5)
    raw = value.ravel()*weight('o_norm.weight')
    gated = check('gated', bf(raw)) if wide else check('gated', raw, abs(raw)/256+1e-10)
    return bf(ordered(weight('wo.weight'), gated))


def attention(read, check, x, history, scalar):
    idx = 'attention.indexer.'

    def ln(name, vector):
        if scalar:
            return scalar.layer_norm(vector, read(idx+name+'.weight'), read(idx+name+'.bias'))
        centered = vector-vector.mean()
        normalized = centered/np.sqrt(np.mean(centered**2)+1e-6)
        return bf(normalized*read(idx+name+'.weight')+read(idx+name+'.bias'))

    query = check('query', scaled(read, 'attention.wq', x)).reshape(16, 256)
    iq = scaled(read, idx+'wq_b', ln('q_input_norm', x))
    iq = check('iq', dynamic(iq, 128, 1e-10)).reshape(4, 128)
    coeff = check('coeff', bf(ordered(read(idx+'weights_proj.weight'), x)))
    index = ln('k_norm', bf(ordered(read(idx+'wk.weight'), x)))
    row = [check('index', dynamic(index, 128, 1e-10))]
    for letter in 'kv':
        row.append(check(letter, dynamic(scaled(read, 'attention.w'+letter, x), 128)))
    history.append(row)
    index, keys, values = (np.stack(group) for group in zip(*history))
    scores = np.maximum(0, index @ iq.T) @ coeff/np.sqrt(512)
    ids = np.argsort(-scores, kind='stable')
    check('selected', ids, integer=True)
    scores = query @ keys[ids].T/16
    probs = np.exp(scores-scores.max(axis=1, keepdims=True))
    out = (probs/probs.sum(axis=1, keepdims=True)) @ values[ids]
    if scalar:
        out = scalar.attend(query, keys[ids], values[ids])
    return scaled(read, 'attention.wo', check('attended', bf(out.ravel())))


def weight_route(logits, bias, scalar):
    # The diagnostic widens normalization only. In particular, a near tie
    # at slot ten must still be resolved by the original FP32 ranks.
    from nano_route_rounding import normalize
    if (logits.shape != (512,) or bias.shape != logits.shape or
            not np.isfinite(logits).all() or not np.isfinite(bias).all()):
        raise ValueError('invalid route inputs')
    ranks = scalar.logistic(logits.astype(np.float32))+bias.astype(np.float32)
    ids = np.argsort(-ranks, kind='stable')[:10]
    return ids, normalize(logits[ids])[1].astype(np.float64)


def routed(read, check, streams, scalar, expert_a8=None, rms=norm, weight_control=False,
           route_control=None):
    shortcut = mix(streams, read('shortcut_moe_reader.read_logit'))
    x = check('shortcut', rms(shortcut, read('shortcut_moe_pre_norm.weight')))
    logits = check('logits', ordered(read('gate.weight'), x))
    scores = sigmoid(logits)
    bias = read('router_biases')
    if weight_control:
        ids, weights = weight_route(logits, bias, scalar)
    else:
        ids = np.argsort(-(scores+bias), kind='stable')[:10]
    if route_control is not None:
        if weight_control or scalar is None:
            raise ValueError('fixed routing requires recomputed ordered weights')
        forced = route_control(logits, bias, scalar)
        if forced is not None:
            ids = forced
    check('ids', ids, integer=True)
    if weight_control:
        weights = check('weights', weights)
    elif scalar:
        selected = scalar.logistic(logits)[ids]
        total = np.cumsum(selected, dtype=np.float32)[-1]
        weights = check('weights', (np.float32(3.16)*(selected/total)).astype(np.float64))
    else:
        weights = check('weights', 3.16*scores[ids]/scores[ids].sum(), 2e-7)
    latent = check('latent', bf(ordered(read('routed_expert_down_proj.weight'), x)))
    if expert_a8:
        latent = dynamic(latent)
    outputs = []
    for i in ids:
        base = f'experts.{i}.'
        first = ordered(mxfp4(read, base+'w1'), latent)
        if expert_a8 in ('fp32', 'preweighted'):
            y = np.maximum(0., 16*np.tanh(first/16))
            if scalar:
                y = y.astype(np.float32)
            hidden = (y*y).astype(np.float64)
        else:
            first = bf(first)
            hidden = (scalar.activate(first, routed=True) if scalar else
                      bf(np.maximum(bf(16*np.tanh(first/16)), 0)**2))
        if expert_a8:
            hidden = dynamic(hidden)
        outputs.append(ordered(mxfp4(read, base+'w2'), hidden))
    raw = np.stack(outputs)
    individual = check('individual', bf(raw))
    if expert_a8 == 'preweighted':
        # Use full W2 results, never reconstructed BF16 observation rows.
        total = np.zeros(raw.shape[1])
        for term in bf(raw*weights[:, None]):
            total = bf(total+term)
    else:
        total = bf(ordered(individual.T, weights))
    total = check('sum', total)
    normalized = check('norm', rms(total, read('routed_expert_norm.weight')))
    return check('up', bf(ordered(read('routed_expert_up_proj.weight'), normalized)))


class History(list):
    def __init__(self):
        super().__init__()
        self.state = np.zeros((24, 64, 128))


def run(read, pattern, trace, scalar=None, independent=False, wide=False, five=False,
        expert_a8=None, carry=False, rms=norm, turns=False, weight_control=False,
        sum_control=None, route_control=None, literal=False):
    if (sum_control is not None or route_control is not None) and not independent:
        raise ValueError('interventions require independent propagation')
    if weight_control and (not carry or scalar is None or expert_a8):
        raise ValueError('weight control requires its own carry trace')
    if carry and not wide:
        raise ValueError('carry requires wide arithmetic')
    writer = scalar.writer if scalar and not wide else write
    histories = [History() for _ in pattern]
    tokens = (1, 42, 17, 42, 2047) if five else (1, 42)
    if sum((five, turns, literal)) > 1:
        raise ValueError('conflicting trace fixtures')
    if literal:
        tokens = (2599, 9056, 1398, 10188, 1460)
    elif turns:
        tokens = TURN_TOKENS
    for pos, token in enumerate(tokens):
        streams = np.tile(read('tok_embeddings.weight', token), (3, 1))
        for layer, kind in enumerate(pattern):
            if kind not in 'M*':
                continue
            prefix = f'{pos}.{layer}.'

            def check(label, expected, limit=0, integer=False):
                if label == 'sum' and sum_control is not None:
                    expected = sum_control((pos, layer), expected)
                actual = trace.take(*expected.shape, dtype='=u4' if integer else '=f4')
                trace.check(prefix+label, actual, expected, limit)
                return expected if independent else actual

            def get(name):
                return read(f'layers.{layer}.'+name)

            x = check('input', receive(get, 'attention', streams, rms))
            if kind == 'M':
                update = recurrence(get, check, x, histories[layer], scalar, wide, carry)
            else:
                update = attention(get, check, x, histories[layer], None if wide else scalar)
            update = check('update', update)
            mixed = writer(get, 'attention', streams, update)
            following = pattern[layer+1]
            if following in '-E':
                moe = following == 'E'

                def feed(name):
                    return read(f'layers.{layer if moe else layer+1}.'+name)

                y = check('feed', receive(feed, 'ffn', mixed, rms))
                base = 'shared_experts.' if moe else 'ffn.ffn.'
                hidden = scaled(feed, base+'w1', y)
                activation = (scalar.activate(hidden) if scalar and not wide else
                              bf(np.maximum(0, 16*np.tanh(hidden/16))**2))
                hidden = check('activation', activation)
                shared = check('shared', scaled(feed, base+'w2', hidden))
                if moe:
                    def select(logits, bias, profile):
                        return route_control((pos, layer), logits, bias, profile)

                    shared = shared + routed(get, check, streams, scalar, expert_a8, rms,
                                             weight_control, select if route_control else None)
                mixed = writer(feed, 'ffn', mixed, shared)
            streams = check('streams', mixed)
            misses = [k for k, v in trace.results.items() if k.startswith(prefix) and v['misses']]
            if misses:
                print(prefix, [(k, trace.results[k]['misses']) for k in misses], flush=True)
        x = rms(mix(streams, read('wide_residual_readout.read_logit')), read('norm.weight'))
        expected = np.concatenate([ordered(read('output.weight', slice(i, i+1024)), x)
                                   for i in range(0, 262144, 1024)])
        actual = trace.take(262144)
        trace.check(f'{pos}.logits', actual, expected)
        top = lambda vector: np.argsort(-vector, kind='stable')[:10]
        trace.check(f'{pos}.top', top(actual), top(expected))
        def logprob(z):
            shifted = z-z.max()
            return shifted-np.log(np.exp(shifted).sum())

        ref = logprob(expected)
        kl = np.exp(ref) @ (ref-logprob(actual))
        print('token', pos, 'greedy', actual.argmax(), expected.argmax(), 'KL', float(kl),
              'top10 overlap', len(set(top(actual)) & set(top(expected))), flush=True)
    trace.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('probe')
    parser.add_argument('root', type=Path)
    parser.add_argument('--trace', type=Path)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument('--scalar-diagnostic', action='store_true')
    profiles.add_argument('--device-diagnostic', action='store_true')
    profiles.add_argument('--wide-diagnostic', action='store_true',
                          help='exact BF16 and stored FP32 comparison for the separate wide image')
    profiles.add_argument('--carry-diagnostic', action='store_true',
                          help='retain binary64 recurrence and convolution before trace rounding')
    profiles.add_argument('--weight-diagnostic', action='store_true',
                          help='carry plus binary64 selected-weight normalization')
    expert = parser.add_mutually_exclusive_group()
    expert.add_argument('--expert-a8', action='store_const', const='bf16',
                        help='dynamic groups of 32 at both routed expert inputs')
    expert.add_argument('--expert-a8-f32', dest='expert_a8', action='store_const', const='fp32',
                        help='also retain the FP32 first projection through the square')
    expert.add_argument('--expert-a8-sum', dest='expert_a8', action='store_const', const='preweighted',
                        help='weight FP32 W2 before rounding and add in BF16 selection order')
    parser.add_argument('--free-running', action='store_true',
                        help='propagate reference outputs only, including through all tokens')
    extent = parser.add_mutually_exclusive_group()
    extent.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    extent.add_argument('--literal', action='store_true', help='five unframed France prompt IDs')
    extent.add_argument('--five', action='store_true', help='exercise four-tap eviction')
    parser.add_argument('--pairwise-rms', action='store_true',
                        help='adjacent-pair FP32 sum in residual RMS operators')
    args = parser.parse_args()
    if args.weight_diagnostic and not args.trace:
        parser.error('weight diagnostic requires a captured weight lane')
    args.carry_diagnostic |= args.weight_diagnostic
    if args.pairwise_rms and (not args.trace or args.expert_a8 or args.scalar_diagnostic
                              or args.wide_diagnostic or args.carry_diagnostic):
        parser.error('pairwise RMS requires its own ordered device trace')
    args.wide_diagnostic |= args.carry_diagnostic
    if args.expert_a8 and (args.scalar_diagnostic or args.wide_diagnostic or not args.trace):
        parser.error('expert A8 requires a separate device trace and compatible profile')
    if args.free_running and not (args.scalar_diagnostic or args.device_diagnostic or args.wide_diagnostic):
        parser.error('free-running requires the rounded arithmetic profile')
    scalar = None
    if args.scalar_diagnostic:
        import nano_ordered as scalar
        print('Linux FP32 arithmetic diagnostic only', flush=True)
    if args.device_diagnostic or args.wide_diagnostic:
        from nano_ordered import device_profile
        scalar = device_profile()
        label = 'Carry' if args.carry_diagnostic else 'Wide' if args.wide_diagnostic else 'Ordered'
        if args.weight_diagnostic:
            label = 'Carry and weight'
        print(label, 'device arithmetic diagnostic only', flush=True)
    weights = reader(args.root)
    pattern = json.loads((args.root/'params.json').read_bytes())['hybrid_layer_pattern']
    command = [args.probe, args.root]
    for fixture in ('turns', 'five', 'literal'):
        if getattr(args, fixture):
            command.append('--' + fixture)

    def replay(trace):
        run(weights, pattern, trace, scalar, args.free_running, args.wide_diagnostic, args.five,
            args.expert_a8, args.carry_diagnostic, pairwise_norm if args.pairwise_rms else norm,
            args.turns, args.weight_diagnostic, literal=args.literal)

    if args.trace:
        with args.trace.open('rb') as stream:
            replay(Trace(stream))
    else:
        replay(Trace(subprocess.check_output(command)))
