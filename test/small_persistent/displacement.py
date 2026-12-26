# SPDX-License-Identifier: Apache-2.0
"""S-V9. Compare completed S-V7 and S-V8 brackets without running inference."""
import hashlib
import json
from pathlib import Path
import sys

import hot_report
import http_holdout
from http_hot import RUNS, require
from retention_report import NV, WIDTH, attribute, payload, steps


def partition(group):
    """Charge each decode upload exactly once. Entry means immediately after prefill."""
    entry = group[0][1]
    seen = initial = later = within = 0
    traffic = 0
    counts = []
    for previous, current in zip(group, group[1:]):
        used, _, _, _, uploads, size, _ = current
        missing = used & ~previous[1]
        first = used & ~seen & ~entry
        require(not first & ~missing, 'unexplained residency')
        require(missing.bit_count() <= uploads and payload(missing) <= size, 'missing traffic')
        initial += first.bit_count()
        later += (missing & ~first).bit_count()
        within += uploads - missing.bit_count()
        traffic += size
        counts.append(uploads)
        seen |= used
    require(initial == (seen & ~entry).bit_count(), 'first use')
    return dict(initial=initial, later=later, within=within, uploads=sum(counts),
                per_step=counts, bytes=traffic, initial_bytes=payload(seen & ~entry)), seen


def classify(mask, prompt, primer):
    # A key may appear in both requests. Keep all four classes disjoint.
    return dict(count=mask.bit_count(), nv=(mask & NV).bit_count(), bytes=payload(mask),
                both=(mask & prompt & primer).bit_count(),
                prompt_only=(mask & prompt & ~primer).bit_count(),
                primer_only=(mask & primer & ~prompt).bit_count(),
                neither=(mask & ~(prompt | primer)).bit_count(),
                layers=[((mask >> start) & ((1 << 384)-1)).bit_count()
                        for start in range(0, WIDTH, 384)])


def compare(control, candidate, primer):
    require(len(control) == len(candidate) >= 2, 'decode length')
    require(all((a[0], a[2], a[-1]) == (b[0], b[2], b[-1])
                for a, b in zip(control, candidate)), 'decode mismatch')
    baseline, used = partition(control)
    trial, _ = partition(candidate)
    prompt, before = control[0][:2]
    after = candidate[0][1]
    lost = classify(used & before & ~after, prompt, primer)
    saved = classify(used & after & ~before, prompt, primer)
    require(lost['count'] - saved['count'] == trial['initial'] - baseline['initial']
            and lost['bytes'] - saved['bytes'] == trial['initial_bytes'] - baseline['initial_bytes'],
            'displacement accounting')
    return dict(control=baseline, candidate=trial, lost=lost, saved=saved,
                unused_lost=classify(before & ~after & ~used, prompt, primer),
                unused_saved=classify(after & ~before & ~used, prompt, primer))


def groups(path):
    entry = None
    samples = json.loads((path/'samples.json').read_text())
    with (path/'server.log').open() as log:
        trace = steps(log)
        for row in samples:
            group = [next(trace, None) for _ in range(row['m'])]
            require(None not in group and [r[2] for r in group] == [row['n']]+[1]*(len(group)-1),
                    'trace length or geometry')
            phases, demand, live = attribute(group, entry)
            require(all(row[k] == phases[k] for k in ('prefill', 'decode'))
                    and demand.bit_count() == row['needed']
                    and (demand & (entry or 0)).bit_count() == row['retained'], 'sample drift')
            yield row, group, demand
            entry = live
        require(next(trace, None) is None, 'trailing trace')


def reuse(extra, chart, follow, live):
    # Count only entries unique to the candidate after prefill and untouched
    # by chart decode. They must survive to follow-up entry to help directly.
    idle = extra & ~chart
    return dict(idle=idle.bit_count(), survived=(idle & live).bit_count(),
                needed=(idle & live & follow).bit_count(),
                needed_bytes=payload(idle & live & follow))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def study(root, holdout):
    # Require successful teardown, schedule, output signatures and provider bracket.
    if holdout:
        result = http_holdout.report(root)
        require(not any(result['failures'].values()), 'failed holdout')
    else:
        result = hot_report.load(root)
    require(json.loads((root/'report.json').read_text()) == result, 'report mismatch')
    return attribution(root, holdout)


def attribution(root, holdout, names=RUNS):
    records = []
    previous = pending = None
    for i, batch in enumerate(zip(*(groups(root/name) for name in names), strict=True)):
        (row, control, demand), (_, candidate, _), (_, replay, _) = batch
        for a, b, c in zip(control, candidate, replay, strict=True):
            require(a[:3] == c[:3] and a[4:] == c[4:], 'control residency drift')
            require((a[0], a[2], a[-1]) == (b[0], b[2], b[-1]), 'routing or token drift')
        if pending is not None:
            extra, chart, live = pending
            records[-1]['primer_reuse'] = reuse(extra, chart, demand, live)
            pending = None
        if row['key'] in ('logo', 'routes') or row['key'].startswith('chart'):
            require(previous is not None, 'missing primer')
            records.append(dict(index=i, key=row['key'], arm=row['arm'],
                                **compare(control, candidate, previous)))
            extra = candidate[0][1] & ~control[0][1] & previous & ~control[0][0]
            chart = 0
            for step in control[1:]:
                chart |= step[0]
            pending = extra, chart, candidate[-1][1]
        previous = demand
    require(pending is None, 'missing follow-up')
    require(len(records) == (12 if holdout else 18), 'incomplete comparison')
    return dict(traces={name: digest(root/name/'server.log')
                        for name in names}, records=records)


if __name__ == '__main__':
    _, sv7, sv8 = sys.argv
    print(json.dumps(dict(sv7=study(Path(sv7), False), sv8=study(Path(sv8), True)), indent=2))
