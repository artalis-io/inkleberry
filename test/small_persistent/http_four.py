# SPDX-License-Identifier: Apache-2.0
"""S-V14. Keep S-V12 intact and append six previously unseen charts."""
import sys

import http_holdout
import http_zero
from http_hot import require, run


def sequence():
    yield from http_zero.sequence()
    for i in range(6):
        yield 'unseen', f'essay{i}', 96
        yield 'unseen', f'chart{i+6}', 16
        yield 'unseen', f'essay{i if i % 2 == 0 else i+6}', 96


def plan(out):
    return http_holdout.plan(out, sequence)


def exercise(call, out):
    return http_holdout.exercise(call, out, sequence, chart_count=12)


if __name__ == '__main__':
    require(sys.argv[-1] in ('--four-charts', '--four-short'), 'unknown workload')
    study = sys.modules[__name__] if sys.argv[-1] == '--four-charts' else None
    run(*sys.argv[1:-1], study=study, candidate_policy='four-uses')
