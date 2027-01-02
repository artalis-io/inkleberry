# SPDX-License-Identifier: Apache-2.0
"""Attribute warm indexed-sparse Nano steps in a private Nsight Systems SQLite export."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median

from nano_performance import load, report


def split_gap(previous, start, submitted, returned):
    """Split idle time at the correlated API's entry and return, without double counting."""
    if start < previous or submitted > start or returned < submitted:
        raise ValueError('overlap, missing correlation or invalid timestamps')
    entry = max(previous, submitted)
    leave = max(entry, min(returned, start))
    return entry - previous, leave - entry, start - leave


def step(begin, end, rows):
    elapsed, calls, host = Counter(), Counter(), Counter()
    previous = begin
    for start, finish, name, submitted, returned in rows:
        if finish <= start or finish > end:
            raise ValueError('invalid activity span')
        gaps = split_gap(previous, start, submitted, returned)
        for key, duration in zip(('before_api', 'during_api', 'after_api'), gaps):
            elapsed[key] += duration
        elapsed[name] += finish - start
        calls[name] += 1
        if name.startswith('ifn_'):
            host['launch_api'] += returned - submitted
        previous = finish
    if previous != end or sum(elapsed.values()) != end - begin:
        raise ValueError('incomplete step')
    return elapsed, calls, host


ROUTE = ('ifn_spark_bf16_gemv/128', 'ifn_parallel_topk', 'ifn_spark_bf16_gemv/192',
         'ifn_mx4_vector_rows/64', 'ifn_capped_square', 'ifn_mx4_vector_rows/48',
         'ifn_ordered_weighted_sum', 'ifn_rms_row', 'ifn_spark_bf16_gemv/768')


ROUTE_R1 = ROUTE[:6] + ('ifn_weighted_rms', ROUTE[-1])
ROUTE_R2 = (ROUTE[0], 'ifn_merge_topk') + ROUTE_R1[2:]


def fork_step(begin, end, rows, layers=28, exposure=None, attention_write=False, band_write=False, schedule=ROUTE):
    """Check the two streams independently and count intersecting GPU time once."""
    primary, = {r[-1] for r in rows if r[2] == 'ifn_mix_rms_pair'}
    streams = {r[-1] for r in rows}
    route, = streams - {primary}
    main = [r for r in rows if r[-1] == primary]
    side = [r for r in rows if r[-1] == route]
    if tuple(r[2] for r in side) != schedule * layers:
        raise ValueError('unexpected routed stream')
    # The first writer publishes mixer output. The second consumes routed output.
    windows = []
    writes = sparse_writes = 0
    for start, finish, name, *_ in main:
        if name == 'ifn_mix_rms_pair':
            if writes:
                raise ValueError('unfinished branch')
            ready, writes = finish, 2
        elif band_write and writes and name == 'ifn_band_gemv/768':
            if writes != 2:
                raise ValueError('unexpected GDP write')
            writes -= 1
        elif writes and name in ('ifn_write_rows', 'ifn_mxfp8_write/384'):
            if writes == 2 and name != 'ifn_write_rows':
                if not attention_write:
                    raise ValueError('fused feed before mixer write')
                sparse_writes += 1
            if writes == 1 and attention_write and name == 'ifn_write_rows':
                raise ValueError('missing fused feed write')
            writes -= 1
            if not writes:
                windows.append((ready, start))
    if writes or len(windows) != layers or sparse_writes != (8 if attention_write else 0):
        raise ValueError('missing writer or paired read')
    for i, (ready, consume) in enumerate(windows):
        if side[i*len(schedule)][0] < ready or side[(i+1)*len(schedule)-1][1] > consume:
            raise ValueError('routed work outside dependency window')

    busy = Counter()
    last = {primary: begin, route: begin}
    active = {}
    solo, shared = Counter(), Counter()
    calls, host = Counter(), Counter()
    previous = begin
    for start, finish, name, submitted, returned, stream in rows:
        if start < last[stream] or finish <= start or finish > end:
            raise ValueError('invalid per-stream span')
        gaps = split_gap(min(start, previous), start, submitted, returned)
        for key, dt in zip(('before_api', 'during_api', 'after_api'), gaps):
            busy[key] += dt
        if name.startswith('ifn_'):
            host['launch_api'] += returned - submitted
        calls[name] += 1
        busy['primary_only' if stream == primary else 'route_only'] += finish-start
        # A sorted launch can intersect only the last activity on the
        # opposite stream. Charge both participants, even for nested spans.
        other = route if stream == primary else primary
        key = ('main/' if stream == primary else 'route/') + name
        active[stream] = key
        overlap = max(0, min(last[other], finish)-start)
        solo[key] += finish-start-overlap
        if overlap:
            solo[active[other]] -= overlap
            shared[active[other]] += overlap
            shared[key] += overlap
        busy['both'] += overlap
        previous = max(previous, finish)
        last[stream] = finish
    for k in ('primary_only', 'route_only'):
        busy[k] -= busy['both']
    if last[primary] != end or sum(busy.values()) != end-begin or min(busy.values()) < 0:
        raise ValueError('incomplete concurrent step')
    if (sum(shared.values()) != 2*busy['both'] or min(solo.values()) < 0
            or sum(solo.values()) != busy['primary_only'] + busy['route_only']):
        raise ValueError('inconsistent operation exposure')
    if exposure is not None:
        exposure[0].update(solo)
        exposure[1].update(shared)
    return busy, calls, host


def logical_routes(rows, schedule=ROUTE):
    """Physical streams change roles at joins. Anchor each route at its unique top-k."""
    side = set()
    for stream in {r[5] for r in rows}:
        ids = [i for i, r in enumerate(rows) if r[5] == stream]
        for j, i in enumerate(ids):
            if rows[i][2] != schedule[1]:
                continue
            group = ids[j-1:j-1+len(schedule)]
            if tuple(rows[k][2] for k in group) != schedule or side.intersection(group):
                raise ValueError('broken physical route')
            side.update(group)
    return [(*r[:5], int(i in side)) for i, r in enumerate(rows)]


class GraphProfile:
    """Nsight node-mode export for the seven fixed-field requests."""
    def __init__(self, db, fixed=False, schedule=ROUTE):
        self.schedule = schedule
        self.fixed = fixed
        self.launches = set()
        self.updates = []
        for key, name, start, end in db.execute(
                'SELECT correlationId,value,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME '
                'JOIN StringIds ON id=nameId WHERE value LIKE "cudaGraph%" ORDER BY start'):
            if name.startswith('cudaGraphLaunch_'):
                self.launches.add(key)
            elif name.startswith(('cudaGraphExecKernelNodeSetParams_', 'cudaGraphKernelNodeGetParams_')):
                self.updates.append((start, end, name.startswith('cudaGraphExec')))
        if fixed and self.updates:
            raise ValueError('fixed replay must have no kernel parameter APIs')
        if len(self.launches) != 210:
            raise ValueError('expected 210 graph launches')
        self.pairs = {}
        self.signatures = {}
        self.totals = Counter()

    def window(self, begin, end, rows, step):
        # The input setter and final winner transfer bracket exactly one launch.
        if (len(rows) < 3 or rows[0][2] != 'ifn_step_inputs' or rows[-1][2] != 'd2h/4'
                or rows[0][5] != rows[-1][5] or rows[0][7] or rows[-1][7]):
            raise ValueError('missing graph boundary')
        nodes = rows[1:-1]
        key, = {r[6] for r in nodes}
        if key not in self.launches:
            raise ValueError('missing or duplicate graph launch')
        self.launches.remove(key)
        graph, = {r[8] for r in nodes if r[2] != 'fill'}
        pair = frozenset(r[5] for r in nodes if r[2] != 'fill')
        if graph is None:
            raise ValueError('missing kernel graph ID')
        if len(pair) != 2 or rows[0][5] in pair:
            raise ValueError('invalid graph kernel streams')
        parity = (step % 31) % 2
        if self.pairs.setdefault(parity, (graph, pair)) != (graph, pair):
            raise ValueError('unstable parity mapping')
        signature = {r[7]: (r[5], r[2]) for r in nodes}
        if (len(signature) != len(nodes) or not all(signature)
                or self.signatures.setdefault(graph, signature) != signature):
            raise ValueError('missing, repeated or reassigned graph node')
        last = {}
        prev = begin
        for i, r in enumerate(rows):
            a, b, _, _, _, stream = r[:6]
            if a < last.get(stream, begin) or stream not in pair | {rows[0][5]}:
                raise ValueError('invalid physical stream')
            last[stream] = b
            if step >= 31:
                gap = max(0, a-prev)
                self.totals['intra_graph_idle' if 1 < i < len(rows)-1 else 'inter_launch_idle'] += gap
            prev = max(prev, b)
        start, stop = nodes[0][3:5]
        updates = [(a, b, setter) for a, b, setter in self.updates if begin <= a < start]
        if self.fixed:
            names = Counter(r[2] for r in nodes)
            if (names['ifn_select_fixed'] != 8 or names['ifn_index_fixed'] != 8 or
                    names['ifn_bitonic_indices'] or names['ifn_index_warp_scores']):
                raise ValueError('unexpected fixed replay schedule')
        elif sum(setter for _, _, setter in updates) != 24:
            raise ValueError('expected three sparse updates per attention layer')
        if step >= 31:
            self.totals['launch_api'] += stop-start
            self.totals['parameter_api'] += sum(b-a for a, b, _ in updates)
            self.totals['parameter_idle'] += sum(max(0, min(b, rows[0][0])-a) for a, b, _ in updates)
        return logical_routes(rows, self.schedule)

    def finish(self, steps, total):
        a, b = self.pairs.values()
        if self.launches or a[0] == b[0] or a[1] & b[1] or steps != 180:
            raise ValueError('expected two disjoint alternating graphs')
        if (self.totals['intra_graph_idle'] + self.totals['inter_launch_idle'] !=
                sum(total[k] for k in ('before_api', 'during_api', 'after_api'))):
            raise ValueError('inconsistent graph idle time')
        return dict(launches=210, warm_launches=steps, forks_per_launch=28,
                    streams={g: sorted(pair) for g, pair in self.pairs.values()},
                    mean_ms={k: v/(steps*1e6) for k, v in self.totals.items()})


def activities(db, first, last, fork=False, graph=False):
    api = {}
    for key, start, end in db.execute(
            'SELECT correlationId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME '
            'WHERE end>=? AND start<?', (first, last)):
        if key in api:
            raise ValueError('ambiguous API ID')
        api[key] = start, end
    streams = set()
    rows = []
    queries = (
        ('KERNEL', 'value,gridX', 'JOIN StringIds ON id=shortName'),
        ('MEMCPY', 'copyKind,bytes', ''),
        ('MEMSET', '"fill",bytes', ''),
    )
    for table, fields, join in queries:
        if graph:
            fields += ',graphNodeId,graphId' if table == 'KERNEL' else (
                ',graphNodeId,NULL' if table == 'MEMSET' else ',NULL,NULL')
        query = (f'SELECT start,end,contextId,streamId,correlationId,{fields} '
                 f'FROM CUPTI_ACTIVITY_KIND_{table} {join} WHERE start>=? AND end<=?')
        for start, end, ctx, stream, key, label, size, *node in db.execute(query, (first, last)):
            streams.add((ctx, stream))
            if table == 'KERNEL':
                if label == 'ifn_mix_rms_pair' and size != 2:
                    raise ValueError('expected two independent read blocks')
                if label in ('ifn_spark_bf16_gemv', 'ifn_band_gemv', 'ifn_mx4_vector_rows',
                             'ifn_mxfp8_project_rows', 'ifn_mxfp8_write', 'ifn_mxfp8_triplet'):
                    label += f'/{size}'
            elif table == 'MEMCPY':
                label = {2: 'd2h', 8: 'd2d'}[label] + f'/{size}'
            rows.append((start, end, label, *api[key]) + ((stream, key, *node) if graph else (stream,) if fork else ()))
    if len(streams) != (6 if graph else 1 + fork) or len({c for c, _ in streams}) != 1:
        raise ValueError('unexpected GPU streams')
    return sorted(rows)


def selection_marks(events):
    """Distinguish returned IDs from the four-byte validation reads."""
    ends = []
    pending = None
    for start, end, size in events:
        if size == 0:
            if pending is not None:
                raise ValueError('missing selected ID')
            pending = end
        elif pending is not None:
            if start < pending or size != 4:
                raise ValueError('unexpected selection transfer')
            ends.append(end)
            pending = None
    if pending is not None:
        raise ValueError('truncated selection')
    return ends


def selection_counts(calls, pick, split):
    return (calls['ifn_argmax_row'] == int(pick and not split)
            and calls['ifn_argmax_parts'] == int(split)
            and calls['ifn_argmax_finish'] == int(split))


def band_counts(calls, short=False):
    """Distinguish packed GDP launches from tiled vocabulary launches."""
    packed = {key: n for key, n in calls.items() if key.startswith('ifn_band_gemv')}
    if short:
        if packed.pop('ifn_band_gemv/768', 0) != 32 or calls['ifn_spark_bf16_gemv/768'] != 28:
            return False
        if len(packed) != 2:
            return False
    if not packed:
        return True
    if packed.get('ifn_band_gemv/4632') != 32 or calls['ifn_spark_bf16_gemv/4632']:
        return False
    if len(packed) == 1:
        return calls['ifn_spark_bf16_gemv/2048'] == 32
    return (len(packed) == 2 and packed.get('ifn_band_gemv/2048') == 32
            and not calls['ifn_spark_bf16_gemv/2048'])


def expert_counts(calls, pair, four=False):
    if pair and four:
        raise ValueError('conflicting expert grid profiles')
    grids = (48, 64) if four else (96, 128) if pair else (192, 256)
    actual = {k: v for k, v in calls.items() if k.startswith('ifn_mx4_vector_rows')}
    return actual == {f'ifn_mx4_vector_rows/{grid}': 28 for grid in grids}


def projection_counts(calls, rows, write=False, attention_write=False, qkv=False, band_write=False, rounded=False):
    if band_write and (not attention_write or calls.get('ifn_band_gemv/768') != 32):
        return False
    fused = {k: v for k, v in calls.items() if k.startswith('ifn_mxfp8_write')}
    if attention_write and not write:
        return False
    if write:
        n = 40 if attention_write else 32
        if rows != 2 or fused != {'ifn_mxfp8_write/384': n} or calls.get('ifn_write_rows', 0) != (0 if band_write else 72-n):
            return False
    elif fused:
        return False
    joined = {k: v for k, v in calls.items() if k.startswith('ifn_mxfp8_triplet')}
    if joined != ({'ifn_mxfp8_triplet/576': 8} if qkv else {}) or (qkv and not attention_write):
        return False
    actual = {k: v for k, v in calls.items() if k.startswith('ifn_mxfp8_project_rows')}
    if not rows:
        return not actual
    # The 3072-output grid includes 36 ordinary and four wider inputs.
    widths = {64: 16, 128: 8, 768: 40-n if write else 40, 1024: 36, 3072: 4}
    if qkv:
        widths[64] = 0
        widths[1024] -= 8
    expected = {f'ifn_mxfp8_project_rows/{grid // rows}': n for grid, n in widths.items() if n}
    return (actual == expected and not calls.get('ifn_spark_mxfp8_gemv')
            and calls.get('ifn_scaled_round', 0) == (0 if rounded else 8))


def source_counts(calls, stage=False):
    if stage:
        return (not any(k.startswith('d2d/') for k in calls)
                and calls['ifn_dynamic_fp8'] == 88 and calls['ifn_sparse_groups'] == 8)
    if calls['ifn_sparse_groups']:
        return False
    return ({k: n for k, n in calls.items() if k.startswith('d2d/')} ==
            {'d2d/1024': 16, 'd2d/512': 8} and calls['ifn_dynamic_fp8'] == 120)


def finite_counts(calls, inline, fused_gdp=False):
    return (calls['ifn_mark_nonfinite'] == (0 if inline else 41)
            and calls['ifn_gdp_convolve'] == (0 if fused_gdp else 32)
            and calls['ifn_gdp_update'] == 32)


def mix_counts(calls, fused, dual=False, weighted=False):
    if calls.get('ifn_weighted_rms', 0) != (28 if weighted else 0):
        return False
    if calls.get('ifn_mix_rms_pair', 0) != (28 if dual else 0):
        return False
    if dual and not fused:
        return False
    if not fused:
        return not calls.get('ifn_mix_rms')
    return (calls.get('ifn_mix_rms') == (45 if dual else 101) and calls.get('ifn_rms_row', 0) == (0 if weighted else 28)
            and not calls.get('ifn_mix_rows'))


def analyze(db, samples, pick=False, split=False, pair=False, four=False, project=0, mix=False, short=False,
            observe=None, dual=False, fork=False, write=False, attention_write=False, qkv=False,
            warp_index=False, band_write=False, inline=False, softmax=False, source=False, curve=False, rounded=False, stage=False, status_pick=False,
            fused_gdp=False, graph=False, fixed=False, route='base'):
    schedule = {'base': ROUTE, 'r1': ROUTE_R1, 'r2': ROUTE_R2}[route]
    if route != 'base' and not (fixed and fork and mix and dual):
        raise ValueError('route trials require fixed replay with paired mixed reads')
    if fixed and not graph:
        raise ValueError('fixed replay needs graph tracing')
    if graph and not (fork and status_pick and attention_write and band_write and softmax):
        raise ValueError('graph replay requires the concurrent status-pick profile')
    if fused_gdp and not (band_write and inline):
        raise ValueError('fused GDP requires inline checks and packed output')
    if status_pick and not (stage and split):
        raise ValueError('unexpected checked winner schedule')
    if stage and not rounded:
        raise ValueError('unexpected cache stage trial')
    if rounded and not curve:
        raise ValueError('unexpected rounding trial')
    if curve and not source:
        raise ValueError('unexpected activation trial')
    if source and not inline:
        raise ValueError('unexpected projection source trial')
    if softmax and not inline:
        raise ValueError('unexpected softmax trial')
    if inline and not band_write:
        raise ValueError('inline checks require GDP writes')
    if band_write and not (short and warp_index):
        raise ValueError('unexpected GDP write profile')
    if warp_index and not qkv:
        raise ValueError("unexpected index trial")
    if write and not (fork and dual and mix):
        raise ValueError('unexpected fused feed profile')
    pick = pick or split
    timing = report(samples, False)
    tree_attention = timing['profile'] == 'nano-device-tree-attention-trial-v1'
    if tree_attention and not (softmax and inline and fixed and graph):
        raise ValueError('tree attention requires the fixed graph profile')
    if timing['sha256'] != '9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c':
        raise ValueError('unexpected field output')
    if pick:
        marker = 'ifn_argmax_finish' if split else 'ifn_argmax_row'
        marks = selection_marks(db.execute(
            "SELECT start,end,0 FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds "
            "ON id=shortName WHERE value=? UNION ALL "
            "SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 "
            "ORDER BY start", (marker,)))
    else:
        marks = [r[0] for r in db.execute(
            'SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND bytes=1048576 '
            'ORDER BY end')]
    if len(marks) != 7 * 31:
        raise ValueError('expected one cold and six warm requests')
    replay = GraphProfile(db, fixed, schedule) if graph else None
    first = 0 if graph else 31
    rows = iter(activities(db, marks[first], marks[-1], fork, graph))
    current = next(rows, None)
    total, api = Counter(), Counter()
    exposure = Counter(), Counter()
    spans = []
    counts = None
    for i in range(first, len(marks)-1):
        # Exclude reset and prefill through the next request's first logit row.
        begin, end = marks[i:i+2]
        window = []
        while current and current[0] < end:
            window.append(current)
            current = next(rows, None)
        if (i+1) % 31 == 0:
            continue
        if graph:
            window = replay.window(begin, end, window, i)
            if i < 31:
                fork_step(begin, end, window, attention_write=True, band_write=True, schedule=schedule)
                continue
        elapsed, calls, host = (fork_step(begin, end, window, exposure=exposure, attention_write=attention_write, band_write=band_write, schedule=schedule) if fork
                                else step(begin, end, window))
        if source and calls['ifn_curve_square'] != (0 if curve else 32):
            raise ValueError('unexpected feed curve schedule')
        if source and not source_counts(calls, stage):
            raise ValueError('unexpected activation staging schedule')
        heads = (calls['ifn_head_softmax'], calls['ifn_tree_attention'], calls['ifn_sparse_values'])
        if inline and heads != (0 if tree_attention else 8, 8 if tree_attention else 0,
                                0 if softmax else 8):
            raise ValueError('unexpected attention value schedule')
        if band_write and not finite_counts(calls, inline, fused_gdp):
            raise ValueError('unexpected finite scan schedule')
        if qkv and (calls['ifn_index_fixed' if fixed else 'ifn_index_warp_scores'], calls['ifn_index_scores']) != (
                (8, 0) if warp_index else (0, 8)):
            raise ValueError('unexpected index scoring schedule')
        if (not expert_counts(calls, pair, four) or not projection_counts(calls, project, write, attention_write, qkv, band_write, rounded)
                or not mix_counts(calls, mix, dual, route != 'base') or calls['d2h/1048576'] != 1 - pick or calls['d2h/4'] != 1 + pick - status_pick
                or not selection_counts(calls, pick, split) or not band_counts(calls, short)
                or (counts is not None and counts != calls)):
            raise ValueError('unexpected decode schedule')
        if observe is not None:
            observe(window)
        counts = calls
        if graph:
            # One launch API per graph, regardless of node count.
            host['launch_api'] = window[0][4]-window[0][3] + window[1][4]-window[1][3]
        total.update(elapsed)
        api.update(host)
        spans.append(end-begin)
    scale = len(spans)*1e6
    result = dict(steps=len(spans), profiled_tps=timing['median']['decode_tps'],
                mean_ms=sum(spans)/scale, median_ms=median(spans)/1e6,
                overlapping_launch_ms=api['launch_api']/scale,
                activities={k: [counts[k], v/scale] for k, v in total.most_common()})
    if graph:
        result['graph'] = replay.finish(len(spans), total)
    if fork:
        solo, shared = exposure
        result['operations_ms'] = {
            k: dict(alone=v/scale, concurrent=shared[k]/scale) for k, v in solo.most_common()}
    return result


def check():
    main = [(0, 2, 'ifn_mix_rms_pair', 0, 1, 0), (3, 10, 'ifn_write_rows', 1, 2, 0),
            (20, 21, 'ifn_write_rows', 2, 3, 0)]
    side = [(2+i*2, 4+i*2, k, 1, 2, 1) for i, k in enumerate(ROUTE)]
    for schedule in (ROUTE_R1, ROUTE_R2):
        fused = [(2+i*2, 4+i*2, k, 1, 2, 1) for i, k in enumerate(schedule)]
        window = sorted(main+fused)
        fork_step(0, 21, logical_routes(window, schedule), 1, schedule=schedule)
        for other in (ROUTE, ROUTE_R1, ROUTE_R2):
            if other != schedule:
                try:
                    fork_step(0, 21, logical_routes(window, other), 1, schedule=other)
                except ValueError:
                    continue
                raise AssertionError('wrong route accepted')
    solo, shared = Counter(), Counter()
    rotated = sorted([(*r[:5], 15-r[5]) for r in main+side])
    if logical_routes(rotated) != sorted(main+side):
        raise AssertionError('physical route reconstruction')
    try:
        logical_routes([r for r in rotated if r[2] != ROUTE[-1]])
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete graph route accepted')
    times, _, _ = fork_step(0, 21, sorted(main+side), 1, (solo, shared))
    if (solo['main/ifn_write_rows'] != 1 or shared['main/ifn_write_rows'] != 7
            or solo['main/ifn_mix_rms_pair'] != 2 or sum(shared.values()) != 14):
        raise AssertionError('nested overlap attribution')
    # Identically named operations on different streams must remain distinct.
    twin = [(2, 4, ROUTE[0], 1, 2, 0), main[0], main[-1], (4, 5, 'ifn_write_rows', 1, 2, 0)]
    solo, shared = Counter(), Counter()
    fork_step(0, 21, sorted(twin+side), 1, (solo, shared))
    if shared['main/'+ROUTE[0]] != 2 or shared['route/'+ROUTE[0]] < 2:
        raise AssertionError('simultaneous launches')
    if times['both'] != 7 or times['primary_only'] != 3 or times['route_only'] != 11:
        raise AssertionError('overlap double counted')
    joined = sorted(side + main[:2] + [(20, 21, 'ifn_mxfp8_write/384', 2, 3, 0)])
    if fork_step(0, 21, joined, 1)[0] != times:
        raise AssertionError('fused writer join changed attribution')
    schedule = Counter({'ifn_mxfp8_write/384': 32, 'ifn_write_rows': 40, 'ifn_scaled_round': 8})
    for grid, n in [(32, 16), (64, 8), (384, 8), (512, 36), (1536, 4)]:
        schedule[f'ifn_mxfp8_project_rows/{grid}'] = n
    if not projection_counts(schedule, 2, True) or projection_counts(schedule, 2):
        raise AssertionError('wrong projection profile')
    for k in schedule:
        if projection_counts(schedule + Counter({k: 1}), 2, True):
            raise AssertionError('extra feed launch')
    schedule['ifn_mxfp8_write/384'] = 40
    schedule['ifn_write_rows'] = 32
    del schedule['ifn_mxfp8_project_rows/384']
    if not projection_counts(schedule, 2, True, True) or projection_counts(schedule, 2, True):
        raise AssertionError('attention profile confused with feed only')
    del schedule['ifn_mxfp8_project_rows/32']
    schedule['ifn_mxfp8_project_rows/512'] -= 8
    schedule['ifn_mxfp8_triplet/576'] = 8
    if not projection_counts(schedule, 2, True, True, True) or projection_counts(schedule, 2, True, True):
        raise AssertionError('joined projection profile confused with separate projections')
    for bad in ('ifn_mxfp8_triplet/576', 'ifn_mxfp8_project_rows/32', 'ifn_mxfp8_triplet/512'):
        if projection_counts(schedule + Counter([bad]), 2, True, True, True):
            raise AssertionError('invalid triplet profile accepted')
    copied = Counter({'d2d/1024': 16, 'd2d/512': 8, 'ifn_dynamic_fp8': 120})
    if not source_counts(copied) or source_counts(copied + Counter(['d2d/12288'])):
        raise AssertionError('unexpected activation copy accepted')
    staged = Counter(ifn_dynamic_fp8=88, ifn_sparse_groups=8)
    if (not source_counts(staged, True) or source_counts(copied, True)
            or source_counts(staged + Counter(['d2d/512']), True)):
        raise AssertionError('unexpected sparse cache copies')
    scans = Counter(ifn_gdp_convolve=32, ifn_gdp_update=32)
    if not finite_counts(scans, True) or finite_counts(scans, False):
        raise AssertionError('missing legacy scans')
    fused = Counter(ifn_gdp_update=32)
    if (not finite_counts(fused, True, True) or finite_counts(fused, True)
            or finite_counts(scans, True, True) or finite_counts(Counter(ifn_gdp_update=31), True, True)):
        raise AssertionError('unexpected GDP launch count')
    scans['ifn_mark_nonfinite'] = 41
    if finite_counts(scans, True) or not finite_counts(scans, False):
        raise AssertionError('standalone scans in fused profile')
    stored = schedule.copy()
    del stored['ifn_write_rows']
    stored['ifn_band_gemv/768'] = 32
    rounded = stored.copy()
    del rounded['ifn_scaled_round']
    if (not projection_counts(rounded, 2, True, True, True, True, True)
            or projection_counts(stored, 2, True, True, True, True, True)
            or projection_counts(rounded, 2, True, True, True, True)):
        raise AssertionError('unexpected rounding schedule')
    if (not projection_counts(stored, 2, True, True, True, True)
            or projection_counts(stored, 2, True, True, True)
            or projection_counts(stored + Counter(['ifn_write_rows']), 2, True, True, True, True)
            or projection_counts(stored + Counter(['ifn_band_gemv/768']), 2, True, True, True, True)):
        raise AssertionError('invalid GDP write schedule')
    for bad in (side[:-1], [(1, 3, ROUTE[0], 0, 1, 1)] + side[1:],
                side[:-1] + [(18, 21, ROUTE[-1], 0, 1, 1)],
                [side[0], (3, 5, ROUTE[1], 1, 2, 1)] + side[2:]):
        try:
            fork_step(0, 21, sorted(main+bad), 1)
        except ValueError:
            continue
        raise AssertionError('invalid branch accepted')

    paired = Counter(ifn_mix_rms_pair=28, ifn_mix_rms=45, ifn_rms_row=28)
    if not mix_counts(paired, True, True) or mix_counts(paired, True):
        raise AssertionError('paired residual schedule')
    for key in paired:
        if mix_counts(paired + Counter({key: 1}), True, True):
            raise AssertionError('extra paired read')
    mixed = Counter(ifn_mix_rms=101, ifn_rms_row=28)
    if not mix_counts(mixed, True) or mix_counts(mixed, False):
        raise AssertionError('fused residual schedule')
    for key in ('ifn_mix_rows', 'ifn_mix_rms', 'ifn_rms_row'):
        if mix_counts(mixed + Counter({key: 1}), True):
            raise AssertionError('extra residual launch')

    for rows in (1, 2):
        schedule = Counter(ifn_scaled_round=8)
        for width, n in ((256, 16), (512, 8), (3072, 40), (4096, 36), (12288, 4)):
            schedule[f'ifn_mxfp8_project_rows/{width // (4 * rows)}'] = n
        if not projection_counts(schedule, rows) or projection_counts(schedule, 3 - rows):
            raise AssertionError('projection grids')
        for extra in ('ifn_scaled_round', 'ifn_spark_mxfp8_gemv', 'ifn_mxfp8_project_rows/1'):
            if projection_counts(schedule + Counter({extra: 1}), rows):
                raise AssertionError('unexpected projection launch')

    profiles = {(False, False): (192, 256), (True, False): (96, 128), (False, True): (48, 64)}
    for profile, grids in profiles.items():
        schedule = {f'ifn_mx4_vector_rows/{grid}': 28 for grid in grids}
        for requested in profiles:
            if expert_counts(schedule, *requested) != (requested == profile):
                raise AssertionError('expert grid mismatch')
        schedule['ifn_mx4_vector_rows/1'] = 1
        if expert_counts(schedule, *profile):
            raise AssertionError('unexpected expert launch accepted')
    gdp = Counter({'ifn_band_gemv/4632': 32, 'ifn_spark_bf16_gemv/2048': 32})
    both = Counter({'ifn_band_gemv/4632': 32, 'ifn_band_gemv/2048': 32})
    short = both + Counter({'ifn_band_gemv/768': 32, 'ifn_spark_bf16_gemv/768': 28})
    if not band_counts(short, True) or band_counts(short) or band_counts(both, True):
        raise AssertionError('GDP output schedule')
    for key in short:
        if band_counts(short + Counter({key: 1}), True):
            raise AssertionError('extra projection')
    for sample in (gdp, both):
        if not band_counts(sample):
            raise AssertionError('valid packed matrix schedule rejected')
        for key in sample:
            bad = sample.copy()
            bad[key] -= 1
            if band_counts(bad):
                raise AssertionError('missing matrix launch accepted')
    for extra in ('ifn_band_gemv/1', 'ifn_spark_bf16_gemv/2048', 'ifn_spark_bf16_gemv/4632'):
        if band_counts(both + Counter({extra: 1})):
            raise AssertionError('extra projection accepted')
    single = Counter(ifn_argmax_row=1)
    pair = Counter(ifn_argmax_parts=1, ifn_argmax_finish=1)
    for calls in (single, pair, Counter(), Counter(ifn_argmax_finish=1),
                  Counter(ifn_argmax_parts=2, ifn_argmax_finish=1), pair+single):
        for pick, split, expected in [(False, False, Counter()), (True, False, single),
                                      (True, True, pair)]:
            if selection_counts(calls, pick, split) != (calls == expected):
                raise AssertionError('unexpected greedy launch count')

    events = [(1, 2, 4), (3, 5, 0), (6, 8, 4)]
    if selection_marks(events) != [8]:
        raise AssertionError('status confused with selected ID')
    for invalid in (events[:-1], events[:-1] + [(4, 6, 4)], events[:-1] + [(6, 8, 8)],
                    events[:-1] + [(6, 8, 0)]):
        try:
            selection_marks(invalid)
        except ValueError:
            continue
        raise AssertionError('invalid selection markers accepted')
    rows = [(4, 6, 'ifn_op', 1, 3), (9, 12, 'd2h', 5, 15), (14, 16, 'fill', 8, 10)]
    elapsed, _, host = step(0, 16, rows)
    if elapsed != dict(before_api=1, during_api=5, after_api=3, ifn_op=2, d2h=3, fill=2) or host['launch_api'] != 2:
        raise AssertionError('gap split')
    for bad in (rows[:-1], list(reversed(rows)), [rows[0], (5, 16, 'overlap', 2, 4)],
                [(1, 16, 'late', 2, 4)]):
        try:
            step(0, 16, bad)
        except ValueError:
            continue
        raise AssertionError('invalid timeline accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pick', action='store_true')
    mode.add_argument('--split', action='store_true')
    rows = parser.add_mutually_exclusive_group()
    rows.add_argument('--four', action='store_true', help='require four-row expert grids')
    rows.add_argument('--pair', action='store_true', help='require paired expert grids')
    parser.add_argument('--project', type=int, choices=(1, 2), default=0,
                        help='require fused MXFP8 projections with this many rows per warp')
    parser.add_argument('--short', action='store_true', help='require packed GDP outputs')
    parser.add_argument('--softmax', action='store_true', help='require fused attention values')
    parser.add_argument('--status-pick', action='store_true', help='one checked ID transfer')
    parser.add_argument('--stage', action='store_true', help='require sparse conversion into cache')
    parser.add_argument('--rounded', action='store_true', help='require fused attention rounding')
    parser.add_argument('--curve', action='store_true', help='require fused feed activation')
    parser.add_argument('--source', action='store_true', help='require disjoint projection inputs')
    parser.add_argument('--fused-gdp', action='store_true', help='require exactly 32 joint updates')
    parser.add_argument('--inline', action='store_true', help='require in-writer finite checks')
    parser.add_argument('--band-write', action='store_true', help='require all GDP writes fused')
    parser.add_argument('--attention-write', action='store_true', help='also fuse all eight attention writes')
    parser.add_argument('--warp-index', action='store_true', help='require parallel index heads')
    parser.add_argument('--qkv', action='store_true', help='require eight joined QKV grids')
    parser.add_argument('--write', action='store_true', help='require 32 fused feed writers')
    parser.add_argument('--fork', action='store_true', help='validate concurrent expert routing')
    parser.add_argument('--dual', action='store_true', help='require paired pre-mixer reads')
    parser.add_argument('--mix', action='store_true', help='require combined residual mix and RMS')
    parser.add_argument('--route', choices=('base', 'r1', 'r2'), default='base')
    parser.add_argument('--fixed', action='store_true', help='require zero sparse kernel updates')
    parser.add_argument('--graph', action='store_true', help='verify two parity graphs in node mode')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('directory', nargs='?', type=Path)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.directory:
        uri = (args.directory/'profile.sqlite').resolve().as_uri() + '?mode=ro'
        with sqlite3.connect(uri, uri=True) as db:
            print(json.dumps(analyze(db, load(args.directory, 'ordinary'), args.pick, args.split,
                                     args.pair, args.four, args.project, args.mix, args.short, dual=args.dual,
                                     fork=args.fork, write=args.write, attention_write=args.attention_write,
                                     qkv=args.qkv, warp_index=args.warp_index, band_write=args.band_write, inline=args.inline, softmax=args.softmax, source=args.source, curve=args.curve, rounded=args.rounded, stage=args.stage, status_pick=args.status_pick, fused_gdp=args.fused_gdp, graph=args.graph, fixed=args.fixed, route=args.route), indent=2))
    else:
        parser.error('expected --check or a trace directory')
