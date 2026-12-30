# SPDX-License-Identifier: Apache-2.0
"""Cross one GDP value at the first forced position and track its four-tap history."""
import argparse
from pathlib import Path

import numpy as np

from nano_bf16_reduction import evaluate, nearest_bf16
from nano_connected import History, ordered, reader, receive
from nano_ordered import device_profile
from nano_profile_delta import capture, vector_gate
from nano_real import bf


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


def cross(p, donor, row):
    # Keep every other projection on the receiver's schedule.
    result = dict(p, v=p['v'].copy())
    if result['v'][row] == donor['v'][row]:
        raise ValueError('unchanged intervention')
    result['v'][row] = donor['v'][row]
    return result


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
            if diffs['q'] or diffs['k'] or not diffs['v']:
                raise ValueError('expected first mismatch within WV')
            i = int(np.flatnonzero(p[0]['v'] != p[1]['v'])[0])
            serial, tree, exact = evaluate(weight('wv.weight')[i], x)
            np.testing.assert_array_equal([nearest_bf16(serial), nearest_bf16(tree)],
                                          [proj['v'][i] for proj in p])
            print('wv', i, 'head', i//192, 'value group', (i//64) % 3, 'channel', i % 64,
                  'serial', serial, 'tree', tree, 'exact', exact, 'once', nearest_bf16(exact))
        native, changed = [], []
        for j, (dot, trace) in enumerate(zip(schedules, (left, right))):
            a = advance(weight, banks[j][0], p[j], dot)
            for name, result in a.items():
                np.testing.assert_array_equal(result, trace[name], err_msg=f'{pos}.{j}.{name}')
            trial = cross(p[j], p[1-j], i) if not pos else p[j]
            b = advance(weight, banks[j][1], trial, dot)
            native.append(a)
            changed.append(counts(a, b))
        print('position', pos, 'projections', diffs, 'native', counts(*native),
              'single swap on serial, vector', *changed, flush=True)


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
    trial = cross(p, donor, 1805)
    a, b = History(), History()
    for pos in range(5):
        original = advance(weight, a, p, ordered)
        changed = advance(weight, b, p if pos else trial, ordered)
        delta = counts(original, changed)
        if delta != dict(projected=int(pos == 0), conv=int(pos < 4), state=128, gated=1, update=1):
            raise AssertionError((pos, delta))
    try:
        cross(p, p, 1805)
    except ValueError:
        return
    raise AssertionError('no-op substitution accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    if args.check and not args.paths:
        check()
    elif not args.check and len(args.paths) == 3:
        root, ordered_path, vector_path = args.paths
        base, a = capture(ordered_path)
        donor, b = capture(vector_path)
        print('ordered', a, 'vector', b, flush=True)
        investigate(reader(root), base, donor)
    else:
        parser.error('expected --check or ROOT ORDERED VECTOR')
