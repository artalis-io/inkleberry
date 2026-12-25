# SPDX-License-Identifier: Apache-2.0
"""Offline S-V6 evidence checks and attribution. Raw traces stay on the lab host."""
import json
from pathlib import Path
from statistics import median
import sys

from http_retention import ORDER, require, schedule, validate

WIDTH = 48 * 384
NV = (1 << (40 * 384)) - 1
NV_BYTES = 4608 * 6912 * 18 // 32
MX_BYTES = 4608 * 6912 * 33 // 32


def payload(keys):
    return (keys & NV).bit_count()*NV_BYTES + (keys & ~NV).bit_count()*MX_BYTES


def steps(lines):
    pending = None
    for line in lines:
        if line.startswith('sv6 '):
            require(pending is None, 'duplicate cache snapshot')
            _, demand, live = line.split()
            require(len(demand) == len(live) == WIDTH // 4, 'snapshot width')
            pending = int(demand, 16), int(live, 16)
            require(all(0 <= x < (1 << WIDTH) for x in pending), 'invalid expert mask')
        elif line.startswith('sv5 '):
            require(pending is not None, 'missing cache snapshot')
            _, n, ns, uploads, size, token = line.split()
            yield (*pending, int(n), int(ns), int(uploads), int(size), int(token))
            pending = None
    require(pending is None, 'missing forward record')


def attribute(group, entry):
    # Every distinct key absent on entry must be loaded at least once.
    # Any additional loads result from replacement within the request.
    seen, previous = 0, entry
    report = {}
    for i, (used, live, n, ns, uploads, size, token) in enumerate(group):
        require(ns > 0 and 0 <= token < 200058 and 0 < n <= 8192, 'invalid forward')
        require(used and (i == 0 or used.bit_count() == 48*8), 'invalid demand')
        require(0 <= uploads <= used.bit_count() and
                uploads*NV_BYTES <= size <= uploads*MX_BYTES and
                (size - uploads*NV_BYTES) % (MX_BYTES-NV_BYTES) == 0, 'invalid traffic')
        if previous is not None:
            absent = used & ~previous
            require(not (live & ~(previous | used)), 'unrequested insertion')
            mx = (size - uploads*NV_BYTES) // (MX_BYTES-NV_BYTES)
            require((absent & NV).bit_count() <= uploads-mx <= (used & NV).bit_count()
                    and (absent & ~NV).bit_count() <= mx <= (used & ~NV).bit_count(),
                    'missing upload')
            require(live.bit_count() >= previous.bit_count(), 'shrinking cache')
        phase = 'prefill' if not i else 'decode'
        stats = report.setdefault(phase, dict(ns=0, uploads=0, bytes=0, missing=0, missing_bytes=0))
        stats['ns'] += ns
        stats['uploads'] += uploads
        stats['bytes'] += size
        if entry is not None:
            missing = used & ~seen & ~entry
            stats['missing'] += missing.bit_count()
            stats['missing_bytes'] += payload(missing)
        seen |= used
        previous = live
    return report, seen, previous


def analyze(lines):
    stream = steps(lines)
    refs, rows = {}, []
    entry = None
    for i, (key, n, m) in enumerate(schedule()):
        group = [next(stream, None) for _ in range(m)]
        require(None not in group and [s[2] for s in group] == [n]+[1]*(m-1), 'step count')
        phases, demand, live = attribute(group, entry)
        signature = [(s[0], s[-1]) for s in group]
        require(refs.setdefault(key, signature) == signature, 'routing or token drift')
        if i >= 2:
            trial, slot = divmod(i-2, 3)
            row = dict(trial=trial, arm=ORDER[trial], label=('prefix', 'first', 'repeat')[slot],
                       needed=demand.bit_count(), retained=(demand & entry).bit_count(), **phases)
            if slot == 1:
                row['lost'] = (demand & before & ~entry).bit_count()
                row['gained'] = (demand & ~before & entry).bit_count()
                row['before'] = (demand & before).bit_count()
                row['after_prefill'] = (demand & middle).bit_count()
                row['decode_lost'] = (demand & middle & ~entry).bit_count()
                row['decode_gained'] = (demand & ~middle & entry).bit_count()
            if slot == 0:
                before, middle = entry, group[0][1]
            rows.append(row)
        entry = live
    require(next(stream, None) is None, 'trailing trace')
    return rows


def summarize(rows):
    def distribution(seq):
        values = list(seq)
        return dict(median=median(values), low=min(values), high=max(values))

    result = {}
    for arm in sorted(set(ORDER)):
        first, replay = ([r for r in rows if r['arm'] == arm and r['label'] == label]
                         for label in ('first', 'repeat'))
        require(len(first) == len(replay) == 6 and
                all(x['trial'] == y['trial'] for x, y in zip(first, replay)), 'unpaired trial')
        summary = {k: distribution(r[k] for r in first) for k in
                   ('needed', 'before', 'after_prefill', 'retained', 'decode_lost', 'decode_gained')}
        for phase in ('prefill', 'decode'):
            summary[phase] = {k: distribution(r[phase][k] for r in first) for k in first[0][phase]}
            summary[phase]['extra'] = distribution(r[phase]['uploads'] - r[phase]['missing']
                                                   for r in first)
            summary[phase]['replay_uploads'] = distribution(r[phase]['uploads'] for r in replay)
            summary[phase]['replay_ns'] = distribution(r[phase]['ns'] for r in replay)
            summary[phase]['penalty_ns'] = distribution(x[phase]['ns'] - y[phase]['ns']
                                                        for x, y in zip(first, replay))
        result[arm] = summary
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1])
    require((root/'complete').is_file() and (root/'exit-status').read_text().strip() == '0',
            'unsuccessful capture')
    path = root/'server.log'
    validate(path)
    with path.open() as log:
        rows = analyze(log)
    print(json.dumps(dict(samples=rows, summary=summarize(rows)), indent=2))
