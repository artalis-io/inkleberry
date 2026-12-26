# SPDX-License-Identifier: Apache-2.0
"""S-V13. Screen selective credit on frozen S-V11 picks and S-V12 native controls."""
from copy import deepcopy
import heapq
from itertools import islice
import json
from pathlib import Path
import sys

import displacement
from http_hot import require
from retention_report import payload
from vision_replay import Cache, prime, routes, summarize
from zero_report import FORECAST, verify_traffic

ZERO = 'absent-cap-0'
POLICIES = ('default', ZERO, 'used-cap-3', 'positive-seed', 'after-prefill', 'four-uses')
NATIVE = '543d6ebafe015e06cc19fcc29b2041700fd094a98014ba8ff8b1327076c11992'


class Screen(Cache):
    def __init__(self, policy):
        require(policy in POLICIES, 'unknown screen')
        super().__init__('default' if policy == 'default' else ZERO)
        self.policy = policy
        self.boosts = {}
        self.misses = set()

    def credit(self, key, count, seed, prior):
        value = super().credit(key, count, seed, prior)
        if self.policy == 'used-cap-3':
            value = min(3, value)
        if self.policy == 'positive-seed' and not seed:
            value = 0
        if self.policy == 'four-uses' and count < 4:
            value = 0
        if value > seed:
            self.boosts[key] = (count, seed, value)
        return 0 if self.policy == 'after-prefill' else value

    def layer(self, layer, uses, n):
        if n == 1:
            # Protection excludes this layer until all its picks are served.
            for e in uses:
                key = layer*384+e
                if key not in self.pools[2*(layer >= 40)+e % 2].live:
                    self.misses.add(key)
        return super().layer(layer, uses, n)

    def forward(self, layers, n):
        self.misses.clear()
        if n > 1:
            self.boosts.clear()
        result = super().forward(layers, n)
        if n == 1:
            require(len(self.misses) == result[1], 'decode accounting')
        elif self.policy == 'after-prefill':
            for key, (_, _, value) in self.boosts.items():
                pool = self.pools[2*(key >= 40*384)+key % 2]
                if key in pool.live:
                    self.score[key] = value
                    heapq.heappush(pool.heap, (value, pool.live[key], key))
        return result


def keys(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def chart_delta(base, zero, demand):
    """Report pool differences, not an arbitrary matching between victims and survivors."""
    lost = base.live & ~zero.live
    extra = zero.live & ~base.live
    return dict(lost=list(keys(lost & demand)), gained=list(keys(extra & demand)),
                extra_count=extra.bit_count(), extra_bytes=payload(extra),
                inherited=[[key, *zero.boosts[key], bool(demand & (1 << key))]
                           for key in keys(extra) if key in zero.boosts])


def replay(capture, native, forecast):
    log = capture/'server.log'
    require(displacement.digest(log) == forecast['log'], 'pick log drift')
    caches = {name: Screen(name) for name in POLICIES}
    records = []
    with log.open() as stream:
        picks = (line for line in stream if line.startswith('sv11 '))
        prime(picks, caches)
        # S-V12 appends 36 extra chart requests after the frozen schedule.
        groups = [displacement.groups(capture),
                  islice(displacement.groups(native/'candidate'), len(forecast['records']))]
        for old, new, ref in zip(*groups, forecast['records'], strict=True):
            row, steps, _ = old
            candidate, actual, _ = new
            verify_traffic(row, ref, 'default')
            verify_traffic(candidate, ref, ZERO)
            require(row['signature'] == candidate['signature'], 'output drift')
            totals = {name: [0]*4 for name in POLICIES}
            record = dict(arm=row['arm'], key=row['key'], calls=row['m'], totals=totals)
            focus = row['key'].startswith('chart')
            zero = caches[ZERO]
            if focus:
                shadow = deepcopy(zero)
                shadow.caps = (0, 0)
                record['ticks'] = []
            for j, (a, b) in enumerate(zip(steps, actual, strict=True)):
                n = a[2]
                require((a[0], n, a[-1]) == (b[0], b[2], b[-1]), 'routing drift')
                layers = routes(picks, n)
                require(sum(sum(1 << e for e in u) << (384*l)
                            for l, u in enumerate(layers)) == a[0], 'pick mask drift')
                for name, cache in caches.items():
                    result = cache.forward(layers, n)
                    offset = 2 if j else 0
                    totals[name][offset] += result[1]
                    totals[name][offset+1] += result[2]
                    if name in ('default', ZERO):
                        event = a if name == 'default' else b
                        require(result == (event[1], *event[4:6]), 'native replay drift')
                if focus:
                    shadow.forward(layers, n)
                    if j == 0:
                        for label, base in [('default', caches['default']), ('same_entry', shadow)]:
                            record[label] = chart_delta(base, zero, steps[1][0])
                    else:
                        tick = {}
                        for label, base in [('default', caches['default']), ('same_entry', shadow)]:
                            tick[label] = dict(added=sorted(zero.misses-base.misses),
                                               saved=sorted(base.misses-zero.misses))
                        record['ticks'].append(tick)
            records.append(record)
        require(next(picks, None) is None, 'trailing picks')
    return dict(records=records, summary=summarize(records, POLICIES))


def report(root, native):
    path = root/'final.json'
    require(displacement.digest(path) == FORECAST and
            displacement.digest(native/'report.json') == NATIVE, 'baseline report drift')
    forecasts = json.loads(path.read_text())['workloads']
    return {key: replay(root/key/'capture', native/key, forecasts[key]) for key in ('charts', 'short')}


if __name__ == '__main__':
    _, capture, native = sys.argv
    print(json.dumps(report(Path(capture), Path(native)), indent=2))
