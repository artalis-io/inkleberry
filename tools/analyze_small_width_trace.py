"""Reconcile one warm Small decode capture by verification width, across both GPUs."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import (checked_stage_events, device_intervals, expert_events,
                                    expert_layouts, expert_uploads, stage_activity, stripe_post_windows)
from inkling2_small_reference import LAYERS, TOP_K
from analyze_small_submit import decode_events, decode_gaps, owner_calls
from analyze_small_suffix_trace import partition, split_steps
from compare_small_quad import validate
from compare_small_suffix import PIN


def classify(steps, events, scalar):
    fallback = iter(scalar)
    spans = []
    for (a, b), (ids, advance) in zip(steps, events, strict=True):
        width = 1 + len(ids)
        if width not in (1, 2, 4) or not 1 <= advance <= width:
            raise ValueError("Invalid width")
        if width == 1:
            x, y = next(fallback, (-1, -1))
            if not a <= x < y <= b:
                raise ValueError("Missing scalar marker")
        spans.append((a, b, str(width)))
    if next(fallback, None) is not None:
        raise ValueError("Extra scalar marker")
    return spans


def kernel_group(name):
    if 'exact_expert_linear' in name:
        return 'expert'
    if 'linear_bf16' in name or name == 'ifn_small_qkv_rows':
        return 'dense'
    if any(k in name for k in ('attention_state', 'pipeline_values', 'decode_scores', 'clip_one')):
        return 'attention'
    return 'other'


def exclusive(intervals):
    """Time when only a single kernel family is running, excluding every copy."""
    changes = []
    for a, b, kind in intervals:
        changes.extend(((a, kind, 1), (b, kind, -1)))
    active = Counter()
    result = Counter()
    previous = 0
    for t, kind, delta in sorted(changes):
        if len(active) == 1:
            result[next(iter(active))] += t - previous
        active[kind] += delta
        if not active[kind]:
            del active[kind]
        previous = t
    return result


def submission_phases(spans, layers, posts, kernels, uploads):
    """Split each decode step at owner kernel and expert upload boundaries."""
    visits = iter(zip(layers, posts, strict=True))
    work = iter(kernels)
    current = next(work, None)
    starts = [a for a, _, _ in spans]
    parts = []
    for start, end, width in spans:
        left = start
        for _ in range(LAYERS):
            (a, b), (c, d) = next(visits, ((-1, -1), (-1, -1)))
            if not left <= a <= b <= c < d <= end:
                raise ValueError("Invalid layer or expert marker")
            while current and current[0] < a:
                current = next(work, None)
            first, last = c, a
            while current and current[0] < c:
                first = min(first, current[0])
                last = max(last, current[1])
                current = next(work, None)
            if not a <= first < last <= c:
                raise ValueError("Missing or incomplete attention kernels")
            parts.extend(((left, first, width + '_before'), (first, last, width + '_attention'),
                          (last, c, width + '_after')))
            left = d
        parts.append((left, end, width + '_finish'))
    if next(visits, None) is not None:
        raise ValueError("Extra layer marker")
    for a, b, label in stripe_post_windows(posts, uploads):
        width = spans[bisect_right(starts, a)-1][2]
        parts.append((a, b, width + '_' + label))
    return sorted((a, b, label) for a, b, label in parts if a < b)


def detail(db, spans, bounds, experts, rows, layers, posts):
    starts = [a for a, _, _ in spans]

    def index(a, b):
        i = bisect_right(starts, a) - 1
        if i < 0 or not a < b <= spans[i][1]:
            raise ValueError("Activity outside step")
        return i

    device = list(device_intervals(db, bounds))
    per_gpu = [stage_activity(spans, ((a, b) for a, b, d in device if d == gpu), *bounds)
               for gpu in (0, 1)]
    work = [[] for _ in spans]
    totals = defaultdict(Counter)
    for a, b, name in db.execute("""
        SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?""", bounds):
        i = index(a, b)
        work[i].append((a, b, kernel_group(name)))
        totals[spans[i][2]]['launches'] += 1
    peer = []
    for a, b, src, dst, kind, size in db.execute("""
        SELECT start,end,srcKind,dstKind,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=?""", bounds):
        i = index(a, b)
        work[i].append((a, b, 'copy'))
        if src == dst == 2:
            peer.append((a, b))
            totals[spans[i][2]]['peer_leg_' + str(kind)] += size
    for (_, _, label), operations in zip(spans, work, strict=True):
        totals[label].update(exclusive(operations))
    del work
    with_peer = stage_activity(spans, sorted(peer + [(a,b) for a,b,*_ in experts]), *bounds)
    sync = []
    owner = list(owner_calls(db, bounds))
    for a, b, name in owner:
        if name.startswith(('cudaStreamSynchronize', 'cudaEventSynchronize', 'cudaDeviceSynchronize')):
            sync.append((a, b))
            totals[spans[index(a, b)][2]]['sync_calls'] += 1
    synchronized = stage_activity(spans, sorted(sync), *bounds)
    parts = submission_phases(spans, layers, posts,
                              ((a, b) for a, b, _, src, _ in experts if src is None),
                              ((a, b) for a, b, _, src, _ in experts if src is not None))
    gaps = decode_gaps(bounds, parts, decode_events(db, bounds), owner)
    for label, row in rows.items():
        phases = {k.removeprefix(label + '_'): v for k, v in gaps.items() if k.startswith(label + '_')}
        idle = Counter()
        for v in phases.values():
            idle.update(v)
        if idle['idle_ns'] != round(row['idle_s'] * 1e9):
            raise ValueError("Unreconciled idle intervals")
        t = totals[label]
        if t['peer_leg_1'] != t['peer_leg_2']:
            raise ValueError("Unmatched peer legs")
        row.update(launches=t['launches'], sync_calls=t['sync_calls'], peer_bytes=t['peer_leg_1'],
                   sync_s=row['wall_s'] - synchronized[label]['idle_s'],
                   exclusive_s={k: t[k]/1e9 for k in ('expert', 'dense', 'attention', 'other')},
                   both_busy_s=row['wall_s'] + row['idle_s'] - sum(g[label]['idle_s'] for g in per_gpu),
                   idle_detail_ns=dict(idle), idle_phases_ns=phases)
        peer_s = row['wall_s'] - with_peer[label]['idle_s'] - row['kernel_s'] - row['exposed_s']
        row['peer_exposed_s'] = peer_s
        row['other_copy_s'] -= peer_s
        if min(row['other_copy_s'], peer_s, row['both_busy_s']) < -1e-8:
            raise ValueError("Unreconciled overlap")


def stripe_exposure(phases, events, rows):
    """Classify kernel-free transfer intervals by whole-expert imbalance."""
    posts = [(a, b, label.removesuffix('_experts')) for a, b, label in phases
             if label.endswith('_experts')]
    bounds = [(a, b) for a, b, _ in posts]
    if len(posts) != LAYERS * sum(row['calls'] for row in rows.values()):
        raise ValueError('Missing expert callbacks')
    # Subtract each one-device union from the two-device union to obtain
    # time exclusive to the opposite device. Keep kernels from BOTH.
    def measure(device):
        return expert_uploads(bounds, ((a, b, src, n) for a, b, gpu, src, n in events
                                       if src is None or device is None or device == gpu))

    amounts = defaultdict(Counter)
    layouts = [sum(banks) for banks in expert_layouts()]
    visits = zip(posts, measure(None), measure(0), measure(1), strict=True)
    for index, ((_, _, label), all_dma, first, second) in enumerate(visits):
        stats = amounts[label]
        x, y = first['pinned_bytes'], second['pinned_bytes']
        if x + y != all_dma['pinned_bytes'] or all_dma['pageable_bytes']:
            raise ValueError('Invalid stripe upload')
        if not x + y:
            continue
        n = layouts[int(index % LAYERS >= 40)]
        if x % n or y % n:
            raise ValueError('Partial or wrong-format expert upload')
        if (x + y) // n > int(label) * TOP_K:
            raise ValueError('Too many expert uploads')
        t = all_dma['exposed_s']
        both = first['exposed_s'] + second['exposed_s'] - t
        if not -1e-10 <= both <= t + 1e-10:
            raise ValueError('Inconsistent DMA overlap')
        stats['layers_with_dma'] += 1
        stats['bytes'] += x + y
        stats['experts'] += (x + y) // n
        stats['ideal_whole_saved_bytes'] += abs(x - y) // (2 * n) * n
        stats['exposed_s'] += t
        stats['simultaneous_s'] += max(both, 0)
        stats['isolated_s' if x + y == n else 'balanced_s' if x == y else 'unequal_s'] += t
        if not x or not y:
            stats['one_destination_s'] += t
        if x != y:
            stats['heavier_only_s'] += t - (second if x > y else first)['exposed_s']
        stats['gpu0_only_s'] += t - second['exposed_s']
        stats['gpu1_only_s'] += t - first['exposed_s']
    for label, row in rows.items():
        stats = amounts[label]
        if stats['bytes'] != row['expert_bytes'] or abs(stats['exposed_s'] - row['exposed_s']) > 1e-8:
            raise ValueError('Expert DMA outside callbacks')
        row['stripes'] = dict(stats)


def analyze(path, reference):
    root = path.with_suffix('')
    auto = (root / 'suffix.json').exists()
    trial = json.loads((root / ('suffix.json' if auto else 'generation.json')).read_text())
    base = json.loads(reference.read_text())
    policy = 'suffix2-16-width15of16-v1' if auto else 'scalar-stripe-v1'
    if (trial['continuation'] != policy or base['continuation'] != 'scalar-stripe-v1'
            or any(t[k] != PIN[k] for t in (trial, base) for k in ('checkpoint','revision','sha256'))
            or len(trial['runs']) != 2 or trial['prompts'] != base['prompts'][:2]):
        raise ValueError("Wrong rotation or checkpoint")
    for p, r, ref in zip(trial['prompts'], trial['runs'], base['runs'][:2], strict=True):
        if (len(r['tokens']) != base['generate'] or any(r['decode_swap_bytes']+r['prompt_swap_bytes'])
                or any(r[k] != ref[k] for k in ('tokens','logits_sha256','prefill_logits_sha256','tc_picks'))):
            raise ValueError("Divergent or swapped")
        if auto:
            validate(p, r, auto_width=True)
    run = trial['runs'][1]
    events = run['suffix_events'] if auto else [([], 1)]*(len(run['tokens'])-1)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        def ranges(name):
            return list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (name,)))
        [(start,end)] = ranges('ifn_warm_decode')
        scalar = ranges('ifn_scalar_step')
        spans = classify(ranges('ifn_suffix_step') if auto else scalar, events, scalar)
        bounds = spans[0][0], spans[-1][1]
        if not start <= bounds[0] < bounds[1] <= end:
            raise ValueError("Capture truncated")
        tiers = run['decode_expert_tiers']
        experts = list(checked_stage_events(expert_events(db, bounds, staged=True), tiers,
                                            trial['decode_stage']['chunk_mib'] << 20))
        rows = partition(spans, ((a,b) for a,b,_ in device_intervals(db, bounds)), experts)
        if sum(r['expert_bytes'] for r in rows.values()) != sum(t['expert_upload_bytes'] for t in tiers):
            raise ValueError("Missing expert uploads")
        posts = sorted(ranges('ifn_stage_experts') + ranges('ifn_stage_decode_post'))
        detail(db, spans, bounds, experts, rows, ranges('ifn_stage_layer'), posts)
        phases = split_steps(spans, posts)
        stripe_exposure(phases, experts, rows)
        activity = stage_activity(phases, ((a,b) for a,b,_ in device_intervals(db,bounds)), *bounds)
        for label, row in rows.items():
            row['useful'] = sum(n for ids,n in events if str(len(ids)+1) == label)
            row['phases'] = {k:v for k,v in activity.items() if k.startswith(label+'_')}
        wall = (end-start)/1e9
        return dict(widths=rows, wall_s=wall, outside_steps_s=wall-sum(r['wall_s'] for r in rows.values()),
                    measured_s=sum(run['step_seconds' if auto else 'decode_seconds']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('scalar', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.scalar), indent=2, allow_nan=False))
