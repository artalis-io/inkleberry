# SPDX-License-Identifier: Apache-2.0
"""Cross the first GDP value and output gate independently on forced inputs."""
import argparse
from pathlib import Path

import numpy as np

from nano_bf16_reduction import evaluate, nearest_bf16
from nano_connected import History, dynamic, ordered, reader, receive
from nano_logits import describe
from nano_mx_reduction import grouped
from nano_state_rounding import dec
from nano_ordered import device_profile
from nano_profile_delta import capture, vector_gate
from nano_real import bf, fp8


def advance(weight, history, projections, reduction):
    """Preserve both the convolution delay line and a private FP32 state."""
    profile = device_profile()
    projected = np.concatenate([projections[k] for k in 'qkv'])
    history.append(projected)
    del history[:-4]
    taps = np.vstack([weight(k+'_conv1d.weight') for k in 'qkv'])
    z = ordered(np.stack(history, axis=1), taps[:, -len(history):])
    conv = bf(z*profile.logistic(z))
    state, gated = profile.gated(conv, projections.__getitem__, weight, history)
    update = bf(reduction(weight('wo.weight'), gated))
    return dict(projected=projected, conv=conv, state=state.ravel(), gated=gated, update=update)


def counts(left, right):
    return {key: int(np.count_nonzero(left[key] != right[key])) for key in left}


def cross(p, donor, field, row):
    # Keep every other projection on the receiver's schedule.
    result = p.copy()
    result[field] = p[field].copy()
    if result[field][row] == donor[field][row]:
        raise ValueError('unchanged intervention')
    result[field][row] = donor[field][row]
    return result


def adjudicate(w, x, left, right):
    serial, tree, exact = evaluate(w, x)
    np.testing.assert_array_equal([nearest_bf16(serial), nearest_bf16(tree)], [left, right])
    return dict(serial=str(serial), tree=str(tree), exact=str(exact), once=nearest_bf16(exact))


def shared_projection(read, left, right):
    """Compare serial and warp MXFP8 with the exact sum of decoded products."""
    np.testing.assert_array_equal(left['activation'], right['activation'])
    row, = np.flatnonzero(left['shared'] != right['shared'])
    key = 'layers.1.ffn.ffn.w2.'
    w = read(key+'weight', int(row))
    scales = read(key+'qscale_weight', int(row)).reshape(1, -1)
    values = fp8(w.reshape(-1, 32), scales.reshape(-1, 1)).reshape(1, -1)
    x = dynamic(left['activation'].astype(np.float64))
    serial, tree = grouped(values, scales, x, x, 32, raw_output=True)
    # These decoded E4M3 values fit BF16 exactly. Use only the exact
    # product sum of evaluate, which explicitly checks that prerequisite.
    _, _, exact = evaluate(values[0], x)
    np.testing.assert_array_equal([nearest_bf16(dec(s[0])) for s in (serial, tree)],
                                  [r['shared'][row] for r in (left, right)])
    print('shared row', int(row), 'serial', dec(serial[0]), 'tree', dec(tree[0]),
          'exact', exact, 'once', nearest_bf16(exact))


def compare_cross(directory, ordered_path):
    """Check all four captures against the two expected first-block changes."""
    base, digest = capture(directory/'vector.bin')
    donor, _ = capture(ordered_path)
    print('vector', digest)
    for arm, indices in [('gate', [2044]), ('shared', [6724]), ('both', [2044, 6724])]:
        trial, digest = capture(directory/(arm+'.bin'))
        for key, original in base[0, 0].items():
            expected = original.copy()
            if key == 'streams':
                if np.any(expected[indices] == donor[0, 0][key][indices]):
                    raise ValueError('unchanged intervention')
                expected[indices] = donor[0, 0][key][indices]
            np.testing.assert_array_equal(trial[0, 0][key], expected)
        changes = [k for k, v in base.items() if 'ids' in v and set(v['ids']) != set(trial[k]['ids'])]
        print(arm, digest, 'changed memberships', len(changes), 'first', changes[:1])
        for pos in range(5):
            x, y = [t[pos, 'final']['logits'].astype(np.float64) for t in (base, trial)]
            print(pos, 'changed logits', np.count_nonzero(x != y))
        print('fifth', describe(x, y))
        print([(int(i), float(y[i])) for i in np.argsort(-y, kind='stable')[:10]])


def residual_cross(read, streams, receiver, donor, gate):
    """Factor the first block only if both feeds have identical inputs."""
    write = device_profile().writer

    def mixer(name):
        return read('layers.0.'+name)

    def feed(name):
        return read('layers.1.'+name)

    for name in ('feed', 'activation'):
        np.testing.assert_array_equal(receiver[name], donor[name])
    # The donor differs in both projection order and gate. Require that
    # crossing the gate alone reproduces its rounded mixer update.
    np.testing.assert_array_equal(gate['update'], donor['update'])
    original = receiver['streams'].reshape(streams.shape)
    target = donor['streams'].reshape(streams.shape)
    masks = []
    for update in (receiver['update'], gate['update']):
        rows = write(mixer, 'attention', streams, update)
        np.testing.assert_array_equal(receive(feed, 'ffn', rows), receiver['feed'])
        for shared in (receiver['shared'], donor['shared']):
            out = write(feed, 'ffn', rows, shared)
            masks.append(out != original)
    np.testing.assert_array_equal(write(feed, 'ffn', rows, donor['shared']), target)
    baseline, shared_only, gate_only, both = masks
    if baseline.any() or (shared_only & gate_only).any() or not shared_only.any() or not gate_only.any():
        raise ValueError('unexpected interaction between residual changes')
    np.testing.assert_array_equal(shared_only | gate_only, both)
    for name, mask in [('gate', gate_only), ('shared', shared_only)]:
        print(name, 'residual coordinates', np.argwhere(mask).tolist())


def investigate(read, ordered_trace, vector_trace):
    def get(name):
        return read('layers.0.'+name)

    def weight(name):
        return get('attention.'+name)

    schedules = (ordered, vector_gate)
    banks = [[History(), History()] for _ in schedules]
    for pos, token in enumerate((1, 42, 17, 42, 2047)):
        streams = np.tile(read('tok_embeddings.weight', token), (3, 1))
        x = receive(get, 'attention', streams)
        left, right = ordered_trace[pos, 0], vector_trace[pos, 0]
        for row in (left, right):
            np.testing.assert_array_equal(x, row['input'])
        # Gate, decay and beta are inferred. Verify their combined effect
        # on both native traces before interpreting either intervention.
        p = [{k: bf(dot(weight('w'+k+'.weight'), x))
              for k in ('q', 'k', 'v', 'o_gate', '_decay', '_beta')} for dot in schedules]
        diffs = counts(*p)
        if pos == 0:
            if {k: v for k, v in diffs.items() if v} != {'v': 1, 'o_gate': 1}:
                raise ValueError('expected isolated WV and output gate changes')
            indices = {}
            for field in ('v', 'o_gate'):
                i, = np.flatnonzero(p[0][field] != p[1][field])
                indices[field] = i
                verdict = adjudicate(weight('w'+field+'.weight')[i], x,
                                     p[0][field][i], p[1][field][i])
                print('w'+field, i, 'head', i//(192 if field == 'v' else 64),
                      'channel', i % 64, verdict)
            shared_projection(read, left, right)
        native, changed = [], []
        for j, (dot, trace) in enumerate(zip(schedules, (left, right))):
            a = advance(weight, banks[j][0], p[j], dot)
            for name, result in a.items():
                np.testing.assert_array_equal(result, trace[name], err_msg=f'{pos}.{j}.{name}')
            if not pos:
                # The output gate has no history. Verify it leaves both
                # convolution and state intact before discarding this branch.
                alt = cross(p[j], p[1-j], 'o_gate', indices['o_gate'])
                gate = advance(weight, History(), alt, dot)
                for key in ('projected', 'conv', 'state'):
                    np.testing.assert_array_equal(gate[key], a[key])
                print('gate swap on', dot.__name__, counts(a, gate))
                residual_cross(read, streams, trace, (right, left)[j], gate)
            trial = cross(p[j], p[1-j], 'v', indices['v']) if not pos else p[j]
            b = advance(weight, banks[j][1], trial, dot)
            native.append(a)
            changed.append(counts(a, b))
        if np.array_equal(left['gated'], right['gated']):
            rows = np.flatnonzero(left['update'] != right['update'])
            if rows.size:
                i = rows[0]
                verdict = adjudicate(weight('wo.weight')[i], left['gated'],
                                     left['update'][i], right['update'][i])
                print('position', pos, 'first WO change on identical gated input', i, verdict)
        print('position', pos, 'projections', diffs, 'native', counts(*native),
              'WV swap on serial, vector', *changed, flush=True)


def check():
    # One value reaches convolution for four steps, then survives only
    # through recurrence. Exercise a nonzero head and second key/value pair.
    def weight(name):
        if name.endswith('_conv1d.weight'):
            return np.ones((len(p[name[0]]), 4))
        return {'decay.A_log': np.zeros(24), 'decay.dt_bias': np.zeros(24),
                'o_norm.weight': np.ones(1536), 'wo.weight': np.eye(1, 1536, 9*64+13)}[name]

    p = dict(q=np.ones(3072), k=np.ones(9216), v=np.zeros(4608), o_gate=np.ones(1536),
             _decay=np.zeros(24), _beta=np.zeros(72))
    donor = dict(p, v=np.ones(4608))
    trial = cross(p, donor, 'v', 1805)
    a, b = History(), History()
    for pos in range(5):
        original = advance(weight, a, p, ordered)
        changed = advance(weight, b, p if pos else trial, ordered)
        delta = counts(original, changed)
        if delta != dict(projected=int(pos == 0), conv=int(pos < 4), state=128, gated=1, update=1):
            raise AssertionError((pos, delta))
    # A sign change in one gate must affect only its output and WO.
    i = 9*64+13
    alt = cross(trial, dict(trial, o_gate=-p['o_gate']), 'o_gate', i)
    for src, dst in ((trial, alt), (alt, trial)):
        original = advance(weight, History(), src, ordered)
        changed = advance(weight, History(), cross(src, dst, 'o_gate', i), ordered)
        if counts(original, changed) != dict(projected=0, conv=0, state=0, gated=1, update=1):
            raise AssertionError('gate isolation')
    # The tree adds a tiny term to one before cancellation.
    w = np.zeros(256)
    w[[0, 8, 128]] = [1, -1, 2**-25]
    if adjudicate(w, np.ones(256), 2**-25, 0)['once'] != 2**-25:
        raise AssertionError('exact adjudication')
    try:
        cross(p, p, 'v', 1805)
    except ValueError:
        return
    raise AssertionError('no-op substitution accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--cross', type=Path, help='GPU intervention directory')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    if args.cross and len(args.paths) == 1 and not args.check:
        compare_cross(args.cross, args.paths[0])
    elif args.check and not args.paths and not args.cross:
        check()
    elif not args.cross and not args.check and len(args.paths) == 3:
        root, ordered_path, vector_path = args.paths
        base, a = capture(ordered_path)
        donor, b = capture(vector_path)
        print('ordered', a, 'vector', b, flush=True)
        investigate(reader(root), base, donor)
    else:
        parser.error('expected --check or ROOT ORDERED VECTOR')
