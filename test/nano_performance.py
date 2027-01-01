# SPDX-License-Identifier: Apache-2.0
"""Summarize one complete Nano V1 run. Never mix instrumented and ordinary timings."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median, stdev


def positive(value):
    return type(value) is int and 0 < value < 2**64


def timing(row):
    events = row['events_ns']
    if (row['inputs'] != 35 or row['outputs'] != 31 or len(events) != 31
            or not positive(row['elapsed_ns']) or not all(map(positive, events))
            or row['elapsed_ns'] < events[-1] or any(x >= y for x, y in zip(events, events[1:]))):
        raise ValueError('invalid field request, token count or timing')
    return dict(ttft_ms=events[0]/1e6, total_ms=row['elapsed_ns']/1e6,
                decode_tps=1e9*(len(events)-1)/(events[-1]-events[0]))


# The experimental vector binaries share a provider ID. Select the execution
# contract explicitly from the signed build, never infer it from the counters.
# Field order: H2D bytes, D2H bytes, D2D bytes, total copies, host syncs.
TRAFFIC_CONTRACTS = {
    # Prefill validates the first 34 tokens individually. The last prompt
    # position and every subsequent decode return one checked winner.
    'status-pick': {'through_first': (0, 140, 0, 35, 35), 'decode': (0, 120, 0, 30, 30)},
    'sparse-stage': {'through_first': (0, 144, 0, 36, 71), 'decode': (0, 240, 0, 60, 90)},
}


TRAFFIC_CONTRACTS['attention-status-pick'] = TRAFFIC_CONTRACTS['status-pick']
TRAFFIC_CONTRACTS['tree-status-pick'] = TRAFFIC_CONTRACTS['status-pick']


def contract_profile(name):
    if name == 'attention-status-pick':
        return 'nano-device-tree-attention-trial-v1'
    if name == 'tree-status-pick':
        return 'nano-device-tree-rms-trial-v1'
    return 'nano-device-vector-trial-v1'


def report(rows, traffic, *, contract=None):
    mode = 'traffic' if traffic else 'ordinary'
    header, *samples, trailer = rows
    if contract is not None and (not traffic or contract not in TRAFFIC_CONTRACTS
                                 or header['profile'] != contract_profile(contract)):
        raise ValueError('incompatible vector traffic contract')
    if (header['mode'] != mode or not header['profile'] or trailer != {'closed': True}
            or not all(positive(header[k]) for k in ('load_ns', 'prepare_ns', 'device_bytes'))
            or len(samples) != (1 if traffic else 7)):
        raise ValueError('incomplete or incompatible measurement')
    digest = samples[0]['sha256']
    for i, row in enumerate(samples):
        if (row['sample'] != i or row['sha256'] != digest or not re.fullmatch('[a-f0-9]{64}', digest)
                or ('through_first' in row) != traffic or ('decode' in row) != traffic):
            raise ValueError('request order, measurement mode or output changed')
    measured = [timing(row) for row in samples]
    if traffic:
        result = dict(sha256=digest)
        for key in ('through_first', 'decode'):
            values = samples[0][key]
            if contract is not None:
                if (not isinstance(values, list) or not all(type(v) is int for v in values)
                        or tuple(values) != TRAFFIC_CONTRACTS[contract][key]):
                    raise ValueError(f'unexpected {contract} counters in {key}')
            elif len(values) != 5 or not all(positive(v) for v in values[1:]):
                raise ValueError('incomplete backend counters')
            if header['profile'] in ('nano-device-ordered-resident-v1',
                                     'nano-device-ordered-warp8-v1',
                                     'nano-device-ordered-warp16-v1',
                                     'nano-device-ordered-parallel-v1',
                                     'nano-device-ordered-grouped-v1',
                                     'nano-device-ordered-index-v1',
                                     'nano-device-ordered-head-v1',
                                     'nano-device-ordered-rms-v1',
                                     'nano-device-bf16-octet-v1',
                                     'nano-device-bf16-aligned-v1',
                                     'nano-device-mx4-vector-batch-v1', 'nano-device-mx8-vector-v1',
                                     'nano-device-vector-mx8-head-trial-v1',
                                     'nano-device-vector-mx8-gdp-trial-v1',
                                     'nano-device-tree-rms-trial-v1',
                                     'nano-device-tree-attention-trial-v1',
                                     'nano-device-vector-trial-v1'):
                if type(values[0]) is not int or values[0] != 0:
                    raise ValueError(f'unexpected resident upload in {key}')
            elif not positive(values[0]):
                raise ValueError('incomplete backend counters')
            result[key] = dict(zip(('h2d_bytes', 'd2h_bytes', 'd2d_bytes', 'copies', 'syncs'), values))
        result['decode_h2d_per_token'] = result['decode']['h2d_bytes'] / (samples[0]['outputs']-1)
        return result
    cold, *warm = measured
    intervals = sorted((b-a)/1e6 for row in samples[1:]
                       for a, b in zip(row['events_ns'], row['events_ns'][1:]))
    return dict(**header, sha256=digest, cold=cold, warm_samples=warm,
                median={k: median(s[k] for s in warm) for k in cold},
                decode_stdev=stdev(s['decode_tps'] for s in warm),
                inter_token_ms={str(p): intervals[math.ceil(p*len(intervals)/100)-1]
                                for p in (50, 95, 99)})


def summarize(ordinary, traffic, *, contract=None):
    data = report(ordinary, False)
    counters = report(traffic, True, contract=contract)
    if (any(ordinary[0][k] != traffic[0][k] for k in ('profile', 'device_bytes'))
            or data['sha256'] != counters['sha256']):
        raise ValueError('mismatched timing and traffic runs')
    return dict(data, traffic=counters)


def residency(before, candidate, after):
    """Apply the predeclared storage-only contract to complete run reports."""
    matrix = 262144 * 3072 * 2
    if (before['profile'] != 'nano-device-ordered-v1' or after['profile'] != before['profile']
            or candidate['profile'] != 'nano-device-ordered-output-v1'
            or before['device_bytes'] != after['device_bytes']
            or candidate['device_bytes'] != before['device_bytes'] + matrix
            or before['sha256'] != candidate['sha256'] or after['sha256'] != before['sha256']):
        raise ValueError('incompatible output residency controls')
    for phase, tokens in (('through_first', 1), ('decode', 30)):
        expected = before['traffic'][phase].copy()
        expected['h2d_bytes'] -= matrix * tokens
        expected['copies'] -= 32 * tokens
        if expected != candidate['traffic'][phase]:
            raise ValueError(f'unexpected backend traffic in {phase}')
    return timing_gate(before, candidate, after)


def warp(before, candidate, after):
    """Only parallelism within the expert projection may change."""
    if (before['profile'] != 'nano-device-ordered-output-v1'
            or candidate['profile'] != 'nano-device-ordered-output-warp-v1'
            or after['profile'] != before['profile']
            or any(before[k] != candidate[k] or after[k] != before[k]
                   for k in ('sha256', 'device_bytes'))
            or before['traffic'] != candidate['traffic']):
        raise ValueError('incompatible warp controls')
    return timing_gate(before, candidate, after)


def retained(before, candidate, after, source, target, added, **removed):
    """Charge storage once and check every counter over both request phases."""
    if (before['profile'] != source or candidate['profile'] != target
            or after['profile'] != source or before['device_bytes'] != after['device_bytes']
            or candidate['device_bytes'] != before['device_bytes'] + added
            or before['sha256'] != candidate['sha256'] or after['sha256'] != before['sha256']):
        raise ValueError(f'incompatible controls for {target}')
    for phase, tokens in (('through_first', 35), ('decode', 30)):
        expected = before['traffic'][phase].copy()
        for key, delta in removed.items():
            expected[key] -= delta * tokens
        if expected != candidate['traffic'][phase]:
            raise ValueError(f'unexpected {target} traffic in {phase}')
    return timing_gate(before, candidate, after)


def status_pick(before, candidate, after):
    """Check phase-specific deltas. Only one prefill position produces an ID."""
    profile = 'nano-device-vector-trial-v1'
    if (any(run['profile'] != profile for run in (before, candidate, after))
            or any(before[k] != candidate[k] or after[k] != before[k]
                   for k in ('sha256', 'device_bytes'))):
        raise ValueError('incompatible checked winner controls')
    for run, contract in ((before, 'sparse-stage'), (candidate, 'status-pick')):
        for phase, expected in TRAFFIC_CONTRACTS[contract].items():
            counts = run['traffic'][phase]
            if tuple(counts[k] for k in ('h2d_bytes', 'd2h_bytes', 'd2d_bytes', 'copies', 'syncs')) != expected:
                raise ValueError(f'unexpected {contract} traffic in {phase}')
    return timing_gate(before, candidate, after)


def bank(before, candidate, after):
    """Retain 32 sets of seven BF16 matrices instead of staging one."""
    slot = 2 * 3072 * (3072 + 9216 + 4608 + 1536 + 24 + 72 + 1536)
    return retained(before, candidate, after, 'nano-device-ordered-output-warp-v1',
                    'nano-device-ordered-output-warp-gdp-v1', 31 * slot,
                    h2d_bytes=32 * slot, copies=32 * 7)


def feed(before, candidate, after):
    """The immutable dense and shared pairs all use 32-value blocks."""
    weights = 2 * 3072 * (4 * 12288 + 28 * 4096)
    groups = weights // 32
    return retained(before, candidate, after, 'nano-device-ordered-output-warp-gdp-v1',
                    'nano-device-ordered-feed-v1', weights + groups,
                    h2d_bytes=2 * weights + 4 * groups, d2h_bytes=64 * 4, copies=64 * 3, syncs=64)


def routed(before, candidate, after):
    """All 512 experts reside, but only ten were transferred per step."""
    expert = 2 * 4096 * 768 // 32 * 17
    fixed = 2 * (512 * 3072 + 2 * 768 * 3072 + 768) + 4 * 512
    return retained(before, candidate, after, 'nano-device-ordered-feed-v1',
                    'nano-device-ordered-route-v1', 28 * (512 * expert + fixed),
                    h2d_bytes=28 * (10 * expert + fixed), copies=28 * (4 * 10 + 5))


def full(before, candidate, after):
    """Readout vectors are staged only on the last prefill position."""
    if (before['profile'] != 'nano-device-ordered-route-v1'
            or candidate['profile'] != 'nano-device-ordered-resident-v1'
            or after['profile'] != before['profile']
            or before['device_bytes'] != after['device_bytes']
            or candidate['device_bytes'] != before['device_bytes'] + 1_860_964_164
            or before['sha256'] != candidate['sha256'] or after['sha256'] != before['sha256']):
        raise ValueError('incompatible full residency controls')
    for phase, tokens, readouts in (('through_first', 35, 1), ('decode', 30, 30)):
        expected = before['traffic'][phase].copy()
        expected['h2d_bytes'] -= (492_941_758 - 6150) * tokens + 6150 * readouts
        expected['d2h_bytes'] -= 40 * 4 * tokens
        expected['copies'] -= 705 * tokens + 2 * readouts
        expected['syncs'] -= 40 * tokens
        if expected['h2d_bytes'] or expected != candidate['traffic'][phase]:
            raise ValueError(f'unexpected resident traffic in {phase}')
    return timing_gate(before, candidate, after)


def mx8(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-resident-v1',
                    'nano-device-ordered-warp8-v1', 0)


def bf16(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-warp8-v1',
                    'nano-device-ordered-warp16-v1', 0)


def parallel(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-warp16-v1',
                    'nano-device-ordered-parallel-v1', 0)


def grouped(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-parallel-v1',
                    'nano-device-ordered-grouped-v1', 0)


def bitonic_index(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-grouped-v1',
                    'nano-device-ordered-index-v1', 0)


def parallel_heads(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-index-v1',
                    'nano-device-ordered-head-v1', 0)


def warp_rms(before, candidate, after):
    return retained(before, candidate, after, 'nano-device-ordered-head-v1',
                    'nano-device-ordered-rms-v1', 0)


def indexed(before, candidate, after):
    """Eliminate only the per-route readbacks in the resident vector image."""
    profile = 'nano-device-vector-trial-v1'
    # ifn_route_work has two 512-float arrays, ten weights, ten IDs
    # and one invalid word. Both arithmetic schedules must stay fixed.
    return retained(before, candidate, after, profile, profile, 0,
                    d2h_bytes=28*(512*2+10*2+1)*4, copies=28, syncs=28)


def sparse_status(before, candidate, after):
    """Eight mixers each defer nine scale bytes and one sparse status word."""
    profile = 'nano-device-vector-trial-v1'
    return retained(before, candidate, after, profile, profile, 0,
                    d2h_bytes=8*(9+4), copies=16, syncs=16)


def device_pick(before, candidate, after):
    """Replace each returned logit row with one ID. Prefill returns only one row."""
    profile = 'nano-device-vector-trial-v1'
    adjusted = {}
    for phase, rows in (('through_first', 1), ('decode', 30)):
        counters = before['traffic'][phase].copy()
        counters['d2h_bytes'] -= rows * (262144 - 1) * 4
        adjusted[phase] = counters
    return retained(dict(before, traffic=adjusted), candidate, after, profile, profile, 0)


def band_gdp(before, candidate, after):
    """Charge allocated raw fallback capacity, including unused groups."""
    profile = 'nano-device-vector-trial-v1'
    groups = 18528 * 3072 // 256
    delta = 32 * (groups * (384 + 4 - 512) + 8192 * 128)
    return retained(before, candidate, after, profile, profile, delta)


def band_head(before, candidate, after):
    """Only the vocabulary changes relative to the packed GDP control."""
    profile = 'nano-device-vector-trial-v1'
    groups = 262144 * 3072 // 256
    delta = groups * (384 + 4 - 512) + 106496 * 128
    return retained(before, candidate, after, profile, profile, delta)


def timing_gate(before, candidate, after):
    comparisons = []
    if before['warm_samples'] == after['warm_samples']:
        raise ValueError('duplicate control')
    for control in (before, after):
        ratios = {k: candidate['median'][k]/v for k, v in control['median'].items()}
        comparisons.append(ratios)
    passed = all(r['decode_tps'] > 1 and r['ttft_ms'] <= 1.03 and r['total_ms'] <= 1.03
                 for r in comparisons)
    return dict(candidate_to_controls=comparisons, timing_passed=passed)


def load(directory, name):
    return [json.loads(line) for line in (directory/(name + '.jsonl')).read_text().splitlines()]


def read_run(directory, *, contract=None):
    return summarize(load(directory, 'ordinary'), load(directory, 'traffic'), contract=contract)


def check_contract(meter, name, first, decode):
    header = dict(meter[0], profile=contract_profile(name))
    sample = dict(meter[1], through_first=first, decode=decode)
    report([header, sample, meter[2]], True, contract=name)

    def reject(head, row, contract):
        try:
            report([head, row, meter[2]], True, contract=contract)
        except ValueError:
            return
        raise AssertionError('accepted invalid vector traffic')

    reject(header, sample, None)
    reject(meter[0], sample, name)
    for other in TRAFFIC_CONTRACTS:
        if other != name:
            reject(header, sample, other)
    for key in ('through_first', 'decode'):
        values = sample[key]
        reject(header, dict(sample, **{key: values[:-1]}), name)
        for i, original in enumerate(values):
            for bad in (original + 1, float(original), False, None):
                changed = values.copy()
                changed[i] = bad
                reject(header, dict(sample, **{key: changed}), name)


def check():
    head = dict(profile='test', mode='ordinary', device_bytes=1, load_ns=1, prepare_ns=1)
    row = dict(sample=0, sha256='a'*64, inputs=35, outputs=31, elapsed_ns=35_000_000,
               events_ns=[i*1_000_000 for i in range(4, 35)])
    rows = [head, dict(row, events_ns=[i*1_000_000 for i in range(1, 32)]),
            *(dict(row, sample=i) for i in range(1, 7)), dict(closed=True)]
    meter = [dict(head, mode='traffic'), dict(row, through_first=[1]*5, decode=[30]*5), rows[-1]]
    check_contract(meter, 'tree-status-pick', [0, 140, 0, 35, 35], [0, 120, 0, 30, 30])
    check_contract(meter, 'status-pick', [0, 140, 0, 35, 35], [0, 120, 0, 30, 30])
    check_contract(meter, 'sparse-stage', [0, 144, 0, 36, 71], [0, 240, 0, 60, 90])
    data = summarize(rows, meter)
    if (data['median']['decode_tps'] != 1000 or data['median']['ttft_ms'] != 4
            or data['cold']['ttft_ms'] != 1 or data['traffic']['decode_h2d_per_token'] != 1):
        raise AssertionError('first token or warmup included in throughput')
    bad = [dict(sha256='b'*64), dict(events_ns=[1]*31), dict(outputs=30), dict(elapsed_ns=1),
           dict(sample=0), dict(decode=[1]*5)]
    for changed in [rows[:-1], rows[:1]+rows[2:], *[rows[:2]+[dict(rows[2], **v)]+rows[3:] for v in bad]]:
        try:
            summarize(changed, meter)
        except (ValueError, KeyError):
            continue
        raise AssertionError('invalid timing run accepted')
    for key in ('sha256', 'decode'):
        try:
            summarize(rows, [meter[0], dict(meter[1], **{key: 'b'*64 if key == 'sha256' else [0]*5}), meter[2]])
        except ValueError:
            continue
        raise AssertionError('invalid traffic run accepted')

    # Exercise raw counters before constructing already summarized trials.
    for name in ('resident', 'warp8', 'warp16', 'parallel', 'grouped', 'index', 'head'):
        header = dict(meter[0], profile=f'nano-device-ordered-{name}-v1')
        counters = dict(meter[1], through_first=[0, 1, 1, 1, 1], decode=[0, 30, 30, 30, 30])
        report([header, counters, meter[2]], True)
        for key in ('through_first', 'decode'):
            try:
                report([header, dict(counters, **{key: [1]*5}), meter[2]], True)
            except ValueError:
                continue
            raise AssertionError(f'{name} accepted an unexpected upload')

    # A faster result must still preserve bytes, calls and both latency gates.
    matrix = 262144 * 3072 * 2
    baseline = dict(data, profile='nano-device-ordered-v1')
    traffic = {}
    for key, n in (('through_first', 1), ('decode', 30)):
        values = baseline['traffic'][key]
        traffic[key] = values.copy()
        values['h2d_bytes'] += matrix*n
        values['copies'] += 32*n
    candidate = dict(baseline, device_bytes=matrix+1, traffic=traffic,
                     profile='nano-device-ordered-output-v1',
                     median=dict(data['median'], decode_tps=1100))
    post = dict(baseline, warm_samples=[dict(data['median'], total_ms=36)]*6)
    if not residency(baseline, candidate, post)['timing_passed']:
        raise AssertionError('valid timing rejected')
    for key, value in (('decode_tps', 1000), ('ttft_ms', 4.13), ('total_ms', 36.06)):
        slow = dict(candidate, median=dict(candidate['median'], **{key: value}))
        if residency(baseline, slow, post)['timing_passed']:
            raise AssertionError('timing regression accepted')
    trial = dict(candidate, profile='nano-device-ordered-output-warp-v1',
                 median=dict(candidate['median'], decode_tps=1200))
    final = dict(candidate, warm_samples=post['warm_samples'])
    if not warp(candidate, trial, final)['timing_passed']:
        raise AssertionError('valid warp trial rejected')
    for change in (dict(profile='test'), dict(traffic=baseline['traffic']),
                   dict(device_bytes=1), dict(sha256='c'*64)):
        try:
            warp(candidate, dict(trial, **change), final)
        except ValueError:
            continue
        raise AssertionError('incompatible warp trial accepted')
    stored = dict(trial, profile='nano-device-ordered-output-warp-gdp-v1',
                  median=dict(trial['median'], decode_tps=1300),
                  device_bytes=trial['device_bytes'] + 3_821_469_696)
    counts = {}
    for key, n in (('through_first', 35), ('decode', 30)):
        counts[key] = trial['traffic'][key].copy()
        counts[key]['h2d_bytes'] += 3_944_742_912 * n
        counts[key]['copies'] += 224 * n
    control = dict(trial, traffic=counts)
    post_warp = dict(control, warm_samples=post['warm_samples'])
    if not bank(control, stored, post_warp)['timing_passed']:
        raise AssertionError('valid GDP comparison rejected')
    for change in (dict(device_bytes=1), dict(traffic=counts)):
        try:
            bank(control, dict(stored, **change), post_warp)
        except ValueError:
            continue
        raise AssertionError('incompatible GDP trial accepted')
    packed = dict(stored, profile='nano-device-ordered-feed-v1',
                  median=dict(trial['median'], decode_tps=1400),
                  device_bytes=stored['device_bytes'] + 1_038_090_240)
    streamed = {}
    for key, n in (('through_first', 35), ('decode', 30)):
        streamed[key] = stored['traffic'][key].copy()
        for field, delta in dict(h2d_bytes=2_139_095_040, d2h_bytes=256,
                                 copies=192, syncs=64).items():
            streamed[key][field] += delta * n
    control = dict(stored, traffic=streamed)
    end = dict(control, warm_samples=post['warm_samples'])
    if not feed(control, packed, end)['timing_passed']:
        raise AssertionError('valid feed trial rejected')
    streamed['decode']['syncs'] += 1
    try:
        feed(control, packed, end)
    except ValueError:
        pass
    else:
        raise AssertionError('changed synchronization accepted')
    resident = dict(packed, profile='nano-device-ordered-route-v1',
                    median=dict(trial['median'], decode_tps=1500),
                    device_bytes=packed['device_bytes'] + 48_268_150_784)
    uploaded = {}
    for key, n in (('through_first', 35), ('decode', 30)):
        uploaded[key] = packed['traffic'][key].copy()
        uploaded[key]['h2d_bytes'] += n * 1_288_275_968
        uploaded[key]['copies'] += n * 1260
    start = dict(packed, traffic=uploaded)
    end = dict(start, warm_samples=post['warm_samples'])
    if not routed(start, resident, end)['timing_passed']:
        raise AssertionError('valid routed trial rejected')
    uploaded['through_first']['copies'] -= 4
    try:
        routed(start, resident, end)
    except ValueError:
        pass
    else:
        raise AssertionError('missing expert accepted')
    complete = dict(resident, profile='nano-device-ordered-resident-v1',
                    median=dict(trial['median'], decode_tps=1600),
                    device_bytes=resident['device_bytes'] + 1_860_964_164)
    traffic = [dict(meter[0], profile=complete['profile']),
               dict(meter[1], through_first=[0, 1, 1, 1, 1], decode=[0, 30, 30, 30, 30]), meter[2]]
    complete['traffic'] = report(traffic, True)
    for value in (False, 1, -1):
        try:
            report([traffic[0], dict(traffic[1], decode=[value, 30, 30, 30, 30]), traffic[2]], True)
        except ValueError:
            continue
        raise AssertionError('invalid zero-upload report accepted')
    for profile in ('nano-device-bf16-octet-v1', 'nano-device-bf16-aligned-v1',
                    'nano-device-mx4-vector-batch-v1', 'nano-device-mx8-vector-v1',
                    'nano-device-vector-trial-v1'):
        diagnostic = dict(traffic[0], profile=profile)
        if report([diagnostic, *traffic[1:]], True) != complete['traffic']:
            raise AssertionError('resident diagnostic counters changed')
        for key in ('through_first', 'decode'):
            try:
                report([diagnostic, dict(traffic[1], **{key: [1]*5}), traffic[2]], True)
            except ValueError:
                continue
            raise AssertionError('diagnostic upload accepted')
    prior = dict(resident, traffic={})
    for key, n, skipped in (('through_first', 35, 34), ('decode', 30, 0)):
        v = complete['traffic'][key].copy()
        v['h2d_bytes'] = 492_941_758 * n - 6150 * skipped
        v['copies'] += 707 * n - 2 * skipped
        v['d2h_bytes'] += 160 * n
        v['syncs'] += 40 * n
        prior['traffic'][key] = v
    if not full(prior, complete, dict(prior, warm_samples=post['warm_samples']))['timing_passed']:
        raise AssertionError('valid full residency trial rejected')
    vector = dict(complete, profile='nano-device-ordered-warp8-v1',
                  median=dict(trial['median'], decode_tps=1700))
    if not mx8(complete, vector, dict(complete, warm_samples=post['warm_samples']))['timing_passed']:
        raise AssertionError('valid warp8 comparison rejected')
    wide = dict(vector, profile='nano-device-ordered-warp16-v1',
                median=dict(trial['median'], decode_tps=1800))
    if not bf16(vector, wide, dict(vector, warm_samples=post['warm_samples']))['timing_passed']:
        raise AssertionError('valid warp16 comparison rejected')
    ranks = dict(wide, profile='nano-device-ordered-parallel-v1',
                 median=dict(trial['median'], decode_tps=1900))
    if not parallel(wide, ranks, dict(wide, warm_samples=post['warm_samples']))['timing_passed']:
        raise AssertionError('valid parallel selection comparison rejected')
    batch = dict(ranks, profile='nano-device-ordered-grouped-v1',
                 median=dict(trial['median'], decode_tps=2000))
    if not grouped(ranks, batch, dict(ranks, warm_samples=post['warm_samples']))['timing_passed']:
        raise AssertionError('valid grouped comparison rejected')
    for compare, name, rate in ((bitonic_index, 'index', 2100), (parallel_heads, 'head', 2200),
                                (warp_rms, 'rms', 2300)):
        faster = dict(batch, profile=f'nano-device-ordered-{name}-v1',
                      median=dict(trial['median'], decode_tps=rate))
        if not compare(batch, faster, dict(batch, warm_samples=post['warm_samples']))['timing_passed']:
            raise AssertionError(f'valid {name} comparison rejected')
        batch = faster
    control = dict(complete, profile='nano-device-vector-trial-v1', traffic={})
    indexed_run = dict(control, traffic={}, median=dict(complete['median'], decode_tps=3000))
    deferred = dict(indexed_run, traffic={}, median=dict(complete['median'], decode_tps=4000))
    pick = dict(deferred, traffic={}, median=dict(complete['median'], decode_tps=5000))
    for phase, steps, rows in (('through_first', 35, 1), ('decode', 30, 30)):
        common = dict(h2d_bytes=0, d2d_bytes=1_593_344*steps)
        control['traffic'][phase] = dict(common, d2h_bytes=117148*steps + 1048576*rows,
                                         copies=173*steps + rows, syncs=46*steps + rows)
        indexed_run['traffic'][phase] = dict(common, d2h_bytes=108*steps + 1048576*rows,
                                             copies=145*steps + rows, syncs=18*steps + rows)
        deferred['traffic'][phase] = dict(common, d2h_bytes=4*steps + 1048576*rows,
                                          copies=129*steps + rows, syncs=2*steps + rows)
        pick['traffic'][phase] = dict(common, d2h_bytes=4*(steps + rows),
                                      copies=129*steps + rows, syncs=2*steps + rows)
    last = dict(control, warm_samples=post['warm_samples'])
    if not indexed(control, indexed_run, last)['timing_passed']:
        raise AssertionError('valid device routing comparison rejected')
    post_indexed = dict(indexed_run, warm_samples=post['warm_samples'])
    if not sparse_status(indexed_run, deferred, post_indexed)['timing_passed']:
        raise AssertionError('valid sparse comparison rejected')
    post_deferred = dict(deferred, warm_samples=post['warm_samples'])
    if not device_pick(deferred, pick, post_deferred)['timing_passed']:
        raise AssertionError('valid device selection comparison rejected')
    split = dict(pick, device_bytes=56_919_554_052)
    gdp = dict(split, device_bytes=56_070_879_236, median=dict(pick['median'], decode_tps=6000))
    vocab = dict(gdp, device_bytes=55_694_440_452, median=dict(pick['median'], decode_tps=7000))
    post_split = dict(split, warm_samples=post['warm_samples'])
    post_gdp = dict(gdp, warm_samples=post['warm_samples'])
    for compare, first, run, end in ((band_gdp, split, gdp, post_split),
                                     (band_head, gdp, vocab, post_gdp)):
        if not compare(first, run, end)['timing_passed']:
            raise AssertionError('valid reversible packing rejected')
        for change in (dict(device_bytes=run['device_bytes'] - 128), dict(sha256='d' * 64)):
            try:
                compare(first, dict(run, **change), end)
            except ValueError:
                continue
            raise AssertionError('incorrect allocation or output accepted')
    for compare, first, trial, final in ((indexed, control, indexed_run, last),
                                         (sparse_status, indexed_run, deferred, post_indexed),
                                         (device_pick, deferred, pick, post_deferred),
                                         (band_gdp, split, gdp, post_split),
                                         (band_head, gdp, vocab, post_gdp)):
        for phase in ('through_first', 'decode'):
            for field in first['traffic'][phase]:
                bad = {k: v.copy() for k, v in trial['traffic'].items()}
                bad[phase][field] += 1
                try:
                    compare(first, dict(trial, traffic=bad), final)
                except ValueError:
                    continue
                raise AssertionError(f'wrong {phase} {field} accepted')
    for wrong, final in ((candidate, baseline), (dict(candidate, sha256='c'*64), post),
                         (dict(candidate, traffic=baseline['traffic']), post)):
        try:
            residency(baseline, wrong, final)
        except ValueError:
            continue
        raise AssertionError('incompatible comparison accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    trials = parser.add_mutually_exclusive_group()
    comparisons = dict(full=full, routed=routed, feed=feed, bank=bank, warp=warp,
                       resident=residency, mx8=mx8, bf16=bf16, parallel=parallel,
                       grouped=grouped, index=bitonic_index, head=parallel_heads, rms=warp_rms,
                       indexed=indexed, sparse_status=sparse_status, device_pick=device_pick,
                       band_gdp=band_gdp, band_head=band_head)
    trials.add_argument('--traffic-contract', choices=TRAFFIC_CONTRACTS,
                        help='explicit vector build contract for a single run')
    for option in comparisons:
        trials.add_argument('--' + option, type=Path, help='candidate directory with post.jsonl')
    parser.add_argument('directory', nargs='?', type=Path)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.directory:
        data = read_run(args.directory, contract=args.traffic_contract)
        choice = next((name for name in comparisons if getattr(args, name)), None)
        if choice:
            trial = getattr(args, choice)
            candidate = read_run(trial)
            after = report(load(trial, 'post'), False)
            compare = comparisons[choice]
            verdict = compare(data, candidate, after)
            data = dict(before=data, candidate=candidate, after=after, **verdict)
        print(json.dumps(data, indent=2, allow_nan=False))
        if choice and not data['timing_passed']:
            raise SystemExit('candidate missed the timing gate')
    else:
        parser.error('specify --check or a measurement directory')
