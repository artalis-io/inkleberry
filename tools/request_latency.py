#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Pure native-token timeline metrics shared by task and throughput tooling."""
import math
from qualify_batch2 import require


def latency(times, peer=None):
    require(isinstance(times,list) and bool(times) and all(type(t)is int and t>0 for t in times) and
            all(a<b for a,b in zip(times,times[1:])),'invalid token timeline')
    intervals=[(b-a)/1e6 for a,b in zip(times,times[1:])]
    def quantile(values,p):
        return sorted(values)[max(0,math.ceil(p*len(values))-1)] if values else None
    steady=intervals[1:]
    result = {'intervals':len(intervals),'first_gap_ms':intervals[0] if intervals else None,
            'p50_ms':quantile(intervals,.5),'p95_ms':quantile(intervals,.95),'p99_ms':quantile(intervals,.99),
            'steady_p50_ms':quantile(steady,.5),'steady_p95_ms':quantile(steady,.95),
            'steady_p99_ms':quantile(steady,.99),'tail_estimate_only':len(steady)<100}
    if peer is not None:
        for name,values in [('both_active',[(b-a)/1e6 for a,b in zip(times[1:],times[2:]) if b<=peer[-1]]),
                            ('solo_tail',[(b-a)/1e6 for a,b in zip(times[1:],times[2:]) if a>=peer[-1]])]:
            result[name]={'intervals':len(values),'p50_ms':quantile(values,.5),'p95_ms':quantile(values,.95),'p99_ms':quantile(values,.99)}
    return result

