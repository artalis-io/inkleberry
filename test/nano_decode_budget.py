# SPDX-License-Identifier: Apache-2.0
"""Account for the signed packed-output Nano diagnostic. All times are milliseconds."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
import math
import sqlite3
from statistics import mean
from pathlib import Path


GROUPS = {
    'GDP inputs': 'band_gemv/4632',
    'GDP outputs': 'band_gemv/768',
    'GDP convolution and update': 'gdp_convolve gdp_update',
    'Residual reads and RMS': 'mix_rms',
    'Residual writes and broadcast': 'write_rows broadcast_row',
    'Other RMS and normalization': 'rms_row normalize_row',
    'Vocabulary': 'band_gemv/2048',
    'MXFP8 projections': ' '.join(f'mxfp8_project_rows/{n}' for n in (32, 64, 384, 512, 1536)),
    'FP8 activation and rounding': 'dynamic_fp8 scaled_round',
    'MXFP4 expert projections': 'mx4_vector_rows/64 mx4_vector_rows/48',
    'Top-k and expert combination': 'parallel_topk ordered_weighted_sum',
    'Other BF16 projections': ' '.join(f'spark_bf16_gemv/{n}' for n in (4, 128, 192, 768)),
    'Sparse attention and index': 'index_scores bitonic_indices head_softmax sparse_values sparse_status',
    'Square activations': 'curve_square capped_square',
    'Finite checks': 'mark_nonfinite',
    'Greedy selection': 'argmax_parts argmax_finish',
    'Copies and fills': 'd2d/12288 d2d/16384 d2d/1024 d2d/512 d2d/49152 d2h/4 fill',
    'Gap before API': 'before_api',
    'Gap during API': 'during_api',
    'Gap after API': 'after_api',
}


def budget(trace):
    remaining = dict(trace['activities'])
    result = {}
    for group, keys in GROUPS.items():
        calls, ms = 0, 0.0
        for key in keys.split():
            label = key if key.startswith('d2') or key.endswith('_api') or key == 'fill' else 'ifn_' + key
            n, t = remaining.pop(label)
            if type(n) is not int or n < 0 or not math.isfinite(t) or t < 0:
                raise ValueError('invalid activity')
            calls += n
            ms += t
        result[group] = calls, ms
    elapsed = math.fsum(t for n, t in result.values())
    if (trace['steps'] != 180 or remaining or sum(n for n, t in result.values()) != 1121
            or not math.isclose(elapsed, trace['mean_ms'], rel_tol=0, abs_tol=1e-9)):
        raise ValueError('unexpected packed-output timeline')
    return result


def matrix_bytes():
    # 256 BF16 values per group, four-byte index, 96 words plus 32 per exception.
    def band(groups, raw):
        return 388 * groups + 128 * raw

    return {
        'GDP inputs': band(32 * 18528 * 12, 181596),
        'GDP outputs': band(32 * 3072 * 6, 19923),
        'Vocabulary': band(262144 * 12, 103301),
        'Dense and shared MXFP8': (4 * 12288 + 28 * 4096) * 2 * 3072 * 33 // 32,
        'Attention MXFP8': 8 * (2 * 4096 + 512 + 256 + 256) * 3072 * 33 // 32,
        'Routed MXFP4': 28 * 10 * 2 * 4096 * 768 * 17 // 32,
        'Gate and latent BF16': 28 * (512 + 2 * 768) * 3072 * 2,
        'Indexer BF16': 8 * (4 + 128) * 3072 * 2,
    }


def physical(read, write):
    # Raw bytes over the entire single warm NVTX range. Never substitute logical reads.
    if any(type(n) is not int or n <= 0 or n >= 2**64 for n in (read, write)):
        raise ValueError('expected positive DRAM byte counters over 30 intervals')
    return (read + write) / 30


def opportunity(window):
    """Fixed-duration overlap bounds. Omit transfers, gaps and event overhead."""
    kernels = [(name, end-start) for start, end, name, *_ in window if name.startswith('ifn_')]
    reads = [i for i, (name, _) in enumerate(kernels) if name == 'ifn_mix_rms']
    paired = fork = count = 0
    for first, middle, last in zip(reads, reads[1:], reads[2:]):
        if not any(k == 'ifn_parallel_topk' for k, _ in kernels[middle:last]):
            continue
        if not first or kernels[middle-1][0] != 'ifn_write_rows' or kernels[first-1][0] != 'ifn_mark_nonfinite':
            raise ValueError('unexpected pre-mixer schedule')
        paired += min(kernels[first][1], kernels[middle][1])
        fork += min(sum(t for _, t in kernels[first+1:middle]), sum(t for _, t in kernels[middle+1:last]))
        count += 1
    if count != 28 or len(reads) != 101:
        raise ValueError('missing shortcut or mixture')
    return paired / 1000, fork / 1000


def profile(directory):
    from nano_timeline import analyze, load
    bounds = []
    uri = (directory / 'profile.sqlite').resolve().as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as db:
        trace = analyze(db, load(directory, 'ordinary'), split=True, four=True, project=2,
                        mix=True, short=True, observe=lambda window: bounds.append(opportunity(window)))
    print('Ideal overlap in us (paired reads, subsequent branches)', tuple(map(mean, zip(*bounds))))
    return trace


def join_cost(main_end, route_end, consume):
    """Return mutually exclusive branch tails and gap to the consumer."""
    if consume < max(main_end, route_end):
        raise ValueError('early consume')
    return max(0, main_end-route_end), max(0, route_end-main_end), consume-max(main_end, route_end)


def parallel_index(directory):
    from nano_timeline import ROUTE, analyze, load
    totals = Counter()

    def observe(window):
        primary, = {r[-1] for r in window if r[2] == 'ifn_mix_rms_pair'}
        main = [r for r in window if r[-1] == primary]
        side = [r for r in window if r[-1] != primary]
        starts = [i for i, row in enumerate(main) if row[2] == 'ifn_mix_rms_pair']
        for layer, begin in enumerate(starts):
            # fork_step already verified mixer and feed writer order.
            first = next(i for i in range(begin+1, len(main))
                         if main[i][2] in ('ifn_write_rows', 'ifn_mxfp8_write/384'))
            second = next(i for i in range(first+1, len(main)) if main[i][2] == 'ifn_mxfp8_write/384')
            kind = 'GDP' if main[first][2] == 'ifn_write_rows' else 'sparse'
            end = side[(layer+1)*len(ROUTE)-1][1]
            a, b, gap = join_cost(main[second-1][1], end, main[second][0])
            totals[kind+' joins'] += 1
            totals[kind+' route last'] += int(b > 0)
            for name, dt in zip((' main tail', ' route tail', ' join gap'), (a, b, gap)):
                totals[kind+name] += dt

    uri = (directory / 'profile.sqlite').resolve().as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as db:
        trace = analyze(db, load(directory, 'ordinary'), split=True, four=True, project=2,
                        mix=True, short=True, dual=True, fork=True, write=True,
                        attention_write=True, qkv=True, warp_index=True, observe=observe)
    if trace['steps'] != 180 or totals['GDP joins'] != 3600 or totals['sparse joins'] != 1440:
        raise ValueError('incomplete indexed timeline')
    print(json.dumps({k: v if k.endswith(('joins', 'last')) else v / 180e6
                      for k, v in totals.items()}))


def intersections(a, b):
    if (a.keys() != b.keys() or len(a) != 28 or
            any(len(row) != 10 for rows in (a, b) for row in rows.values())):
        raise ValueError('invalid route extent')
    return sum(len(a[k] & b[k]) for k in a)


def reuse(directory):
    """Logical W1+W2 reuse across different prompts. No batch execution."""
    from nano_profile_delta import capture
    from nano_real import TURN_TOKENS, LITERAL_TOKENS
    fixtures = {}
    for name, n in [('five', 5), ('literal', len(LITERAL_TOKENS)), ('turns', len(TURN_TOKENS))]:
        data, digest = capture(directory / (name+'.bin'), positions=n)
        print(name, digest)
        fixtures[name] = [{layer: set(map(int, row['ids'])) for (pos, layer), row in data.items()
                           if pos == i and 'ids' in row} for i in range(n)]
    per_hit = matrix_bytes()['Routed MXFP4'] // 280
    for x, y in combinations(fixtures, 2):
        a, b = fixtures[x], fixtures[y]
        for mode, pairs in [('aligned', zip(a, b)), ('cross', product(a, b))]:
            hits = [intersections(left, right) for left, right in pairs]
            print(x, y, mode, len(hits), sum(hits), sum(hits)*per_hit / len(hits))


def check():
    assert join_cost(10, 4, 12) == (6, 0, 2)
    assert join_cost(3, 10, 10) == (0, 7, 0)
    try:
        join_cost(10, 11, 10)
    except ValueError:
        pass
    else:
        raise AssertionError('missing join accepted')
    first = {i: set(range(10)) for i in range(28)}
    second = {i: set(range(7, 17)) for i in range(28)}
    assert intersections(first, first) == 280 and intersections(first, second) == 84
    del second[1]
    try:
        intersections(first, second)
    except ValueError:
        pass
    else:
        raise AssertionError('missing route accepted')
    activities = {('ifn_' + k if not group.startswith(('Copies', 'Gap')) else k): [1, .125]
                  for group, keys in GROUPS.items() for k in keys.split()}
    activities['ifn_mix_rms'][0] += 1121 - len(activities)
    trace = dict(steps=180, activities=activities, mean_ms=len(activities) * .125)
    budget(trace)
    for bad in (dict(trace, mean_ms=1), dict(trace, steps=181),
                dict(trace, activities=dict(activities, unexpected=[0, 0]))):
        try:
            budget(bad)
        except ValueError:
            continue
        raise AssertionError('bad timeline accepted')
    block = ['mark_nonfinite', 'mix_rms', 'write_rows', 'mix_rms', 'parallel_topk', 'mix_rms']
    names = block * 28 + ['mix_rms'] * 17
    window = [(0, 1000, 'ifn_' + key) for key in names]
    assert opportunity(window) == (28, 28)
    try:
        opportunity(window[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('missing read accepted')
    assert physical(240000000000, 60000000000) == 1e10
    assert matrix_bytes()['GDP outputs'] == 231401856
    try:
        physical(0, 1)
    except ValueError:
        return
    raise AssertionError('missing DRAM read accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--parallel-index', type=Path, metavar='WARM')
    modes.add_argument('--reuse', type=Path, metavar='TRACE_DIRECTORY')
    parser.add_argument('--dram-range-bytes', nargs=2, type=int, metavar=('READ', 'WRITE'))
    parser.add_argument('timeline', nargs='?', type=Path)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.parallel_index:
        parallel_index(args.parallel_index)
    elif args.reuse:
        reuse(args.reuse)
    elif args.timeline:
        trace = profile(args.timeline) if args.timeline.is_dir() else json.loads(args.timeline.read_text())
        for name, (calls, ms) in budget(trace).items():
            print(f'| {name} | {calls} | {ms:.6f} |')
        matrices = matrix_bytes()
        print(matrices)
        totals = {'logical matrix streaming': sum(matrices.values())}
        if args.dram_range_bytes:
            totals['physical DRAM'] = physical(*args.dram_range_bytes)
        for label, per_step in totals.items():
            peak = 1792e9 / per_step
            print(f'{label}: {per_step:.2f} B/step, {peak:.3f} tok/s peak, {peak*.8:.3f} at 80%')
    else:
        parser.error('expected --check or a timeline')
