# SPDX-License-Identifier: Apache-2.0
"""Offline S-V11 singleton cache replay. Private native evidence stays on the lab host."""
from collections import Counter
import heapq
import json
import math
from pathlib import Path
from statistics import median
import sys

import cap_report
import displacement
import http_holdout
from http_hot import require, schedule
from replay import Pool
from retention_report import WIDTH

# Limit on inherited half scores (absent from prompt, present in prompt).
POLICIES = {'default': (0, 0), 'half-score': (15, 15), 'absent-cap-3': (3, 15),
            'absent-cap-1': (1, 15), 'absent-cap-0': (0, 15), 'all-cap-3': (3, 3)}
NATIVE = {'control1': 'default', 'hot1': 'half-score', 'candidate': 'absent-cap-3'}


def routes(lines, n):
    """Preserve first occurrence order and frequency. The current layer is eviction-ineligible."""
    require(1 <= n <= 8192, 'invalid position count')
    result = []
    for layer in range(48):
        line = next(lines, '')
        prefix = f'sv11 {layer} {int(n > 1)} '
        require(line.startswith(prefix) and line.endswith('\n'), 'layer order or phase')
        body = line[len(prefix):-1]
        require(len(body) == 24*n and not set(body).difference('0123456789abcdef'), 'pick encoding')
        ids = [int(body[i:i+3], 16) for i in range(0, len(body), 3)]
        require(max(ids) < 384 and all(len(set(ids[i:i+8])) == 8 for i in range(0, len(ids), 8)),
                'out-of-range or duplicate pick')
        result.append(Counter(ids))
    return result


class Cache:
    def __init__(self, policy):
        self.caps = POLICIES[policy]
        self.pools = [Pool(i) for i in range(4)]
        self.score = [0]*WIDTH
        self.live = 0
        self.track = policy == 'absent-cap-3'
        self.protected = [set() for _ in self.pools]
        self.zero_victims = self.with_three = 0
        self.used = set()

    def credit(self, key, count, seed, prior):
        return min(prior, self.caps[count > 0])

    def layer(self, layer, uses, n):
        base = 384*layer
        pools = self.pools[2:] if layer >= 40 else self.pools[:2]
        score = self.score
        # The layer is protected throughout its scan, so applying its final
        # seed before visiting picks cannot change this layer's victims.
        if n > 1:
            for e in range(384):
                key = base+e
                pool = pools[e % 2]
                resident = key in pool.live
                prior = score[key]//2 if n >= 128 and resident else 0
                seed = 4*(math.isqrt(uses[e])//4)
                score[key] = min(28, max(seed, self.credit(key, uses[e], seed, prior)))
                if resident and e not in uses:
                    heapq.heappush(pool.heap, (score[key], pool.live[key], key))
        else:
            for e in uses:
                score[base+e] = min(31, score[base+e]+4)
        uploads = size = 0
        for g, pool in enumerate(pools):
            # At eviction time, count earlier prompt layers with zero-score
            # victims while an older, unused score-3 entry is still eligible.
            protected = self.protected[2*(layer >= 40)+g]

            def evicted(old, rank):
                protected.discard(old)
                if rank == 0 and old in self.used:
                    self.zero_victims += 1
                    self.with_three += bool(protected)

            observe = self.track and n > 1
            moved = pool.visit(layer, (e for e in uses if e % 2 == g), score,
                               on_evict=evicted if observe else None)
            if observe:
                protected.update(base+e for e in range(g, 384, 2)
                                 if e not in uses and score[base+e] == 3 and base+e in pool.live)
            uploads += moved//pool.bytes
            size += moved
            # Bound stale entries left behind by repeated touches and reseeding.
            if len(pool.heap) > 3*pool.size:
                pool.heap = [(score[k], age, k) for k, age in pool.live.items()]
                heapq.heapify(pool.heap)
        if self.track and n > 1:
            self.used.update(base+e for e in uses)
        return uploads, size

    def forward(self, layers, n):
        uploads = size = 0
        self.used.clear()
        for protected in self.protected:
            protected.clear()
        self.zero_victims = self.with_three = 0
        for layer, uses in enumerate(layers):
            count, moved = self.layer(layer, uses, n)
            uploads += count
            size += moved
        bits = bytearray(WIDTH//8)
        for pool in self.pools:
            for key in pool.live:
                bits[key//8] |= 1 << (key % 8)
        self.live = int.from_bytes(bits, 'little')
        return self.live, uploads, size


def prime(picks, caches):
    # worker.c prepares the greedy lane with a 2-token, 2-output probe.
    # History resets before HTTP, while expert residency survives.
    for n in (2, 1):
        layers = routes(picks, n)
        for cache in caches.values():
            cache.forward(layers, n)


def validate_capture(root, baseline, holdout):
    path = root/'capture'
    require((root/'complete').is_file() and (path/'complete').is_file()
            and (root/'exit-status').read_text().strip() == '0'
            and (root/'services.before').read_bytes() == (root/'services.after').read_bytes(),
            'incomplete capture')
    config = json.loads((path/'config.json').read_text())
    require(config['policy'] == 'default' and config['context'] == 8704, 'capture profile')
    if holdout:
        for name in ('inputs.json', 'answers.json'):
            require((path/name).read_bytes() == (baseline/'control1'/name).read_bytes(),
                    'holdout drift')
    return path


def replay(root, baseline, holdout):
    path = validate_capture(root, baseline, holdout)
    plan = http_holdout.plan(path) if holdout else list(schedule())
    caches = {name: Cache(name) for name in POLICIES}
    records = []
    with (path/'server.log').open() as log:
        picks = (line for line in log if line.startswith('sv11 '))
        prime(picks, caches)
        streams = [displacement.groups(p) for p in (path, *(baseline/k for k in NATIVE))]
        for i, batch in enumerate(zip(*streams, plan, strict=True)):
            (row, group, _), *native, expected = batch
            require((row['arm'], row['key'], row['m']) == expected, 'schedule drift')
            for ref, _, _ in native:
                require(all(row[k] == ref[k] for k in ('n', 'm', 'key', 'arm', 'signature')),
                        'choice or schedule mismatch')
            totals = {name: [0]*4 for name in caches}
            for j, (demand, live, n, _, count, size, token) in enumerate(group):
                layers = routes(picks, n)
                mask = sum(sum(1 << e for e in uses) << (384*l) for l, uses in enumerate(layers))
                require(mask == demand, f'pick mask mismatch at {i}/{j}')
                actual = {}
                for name, cache in caches.items():
                    actual[name] = cache.forward(layers, n)
                    offset = 2 if j else 0
                    totals[name][offset] += actual[name][1]
                    totals[name][offset+1] += actual[name][2]
                if not j:
                    cap = caches['absent-cap-3']
                    victims = dict(zero=cap.zero_victims, with_three=cap.with_three)
                require(actual['default'] == (live, count, size), f'capture mismatch at {i}/{j}')
                for name, (_, events, _) in zip(NATIVE.values(), native):
                    used, resident, positions, _, uploads, moved, choice = events[j]
                    require((used, positions, choice) == (demand, n, token)
                            and actual[name] == (resident, uploads, moved),
                            f'{name} mismatch at {i}/{j}')
            records.append(dict(arm=row['arm'], key=row['key'], calls=len(group), totals=totals,
                                cap_victims=victims))
        require(next(picks, None) is None, 'trailing picks')
    return dict(log=displacement.digest(path/'server.log'), records=records)


def summarize(records, policies=POLICIES):
    # The two warmups precede six primer / prefix / follow-up trials per arm.
    arms = {}
    for i in range(2, len(records), 3):
        if records[i]['arm'] == 'stress':
            break
        primer, prefix, follow = records[i:i+3]
        require(primer['arm'] == prefix['arm'] == follow['arm'], 'mixed trial')
        arms.setdefault(prefix['arm'], []).append((prefix, follow))

    def traffic(pair, policy):
        a, b = [row['totals'][policy] for row in pair]
        return dict(prefix_prefill=a[1], prefix_decode=a[3], follow_prefill=b[1],
                    follow_decode=b[3], pair=a[1]+a[3]+b[1]+b[3])

    result = {}
    for arm, pairs in arms.items():
        require(len(pairs) == 6, 'trial count')
        baseline = [traffic(pair, 'default') for pair in pairs]
        stats = {}
        for policy in policies:
            totals = [traffic(pair, policy) for pair in pairs]
            changes = {}
            for phase in baseline[0]:
                require(all(b[phase] > 0 for b in baseline), 'zero baseline traffic')
                pct = [100*(t[phase]/b[phase]-1) for t, b in zip(totals, baseline)]
                changes[phase] = [median(pct), min(pct), max(pct)]
            stats[policy] = dict(prefix_decode_uploads=sum(a['totals'][policy][2] for a, _ in pairs),
                                 pair_bytes=sum(t['pair'] for t in totals),
                                 delta_bytes_pct=changes)
        result[arm] = stats
    return result


def report(root, baseline):
    result = {}
    for name in ('charts', 'short'):
        holdout = name == 'charts'
        checked = cap_report.report(baseline/name, holdout)
        if result:
            require(result['charts']['providers'] == checked['providers'], 'provider drift')
        result[name] = replay(root/name, baseline/name, holdout)
        result[name]['providers'] = checked['providers']
        result[name]['summary'] = summarize(result[name]['records'])
    return dict(columns=['prefill_uploads', 'prefill_bytes', 'decode_uploads', 'decode_bytes'],
                policies=POLICIES, workloads=result)


if __name__ == '__main__':
    _, capture, baseline = sys.argv
    print(json.dumps(report(Path(capture), Path(baseline)), indent=2))
