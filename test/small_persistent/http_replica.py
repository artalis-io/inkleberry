# SPDX-License-Identifier: Apache-2.0
"""S-V15. Repeat S-V14, then balance chart and full-window trial positions."""
import itertools
import sys

import http_four
import http_holdout
from http_hot import require, run

ARMS = ('replica3', 'replica6', 'context')


def sequence():
    yield from http_four.sequence()
    # Each arm runs twice in each position. Keep the S-V14 primer for
    # each chart and balance repeated and unrelated follow-ups.
    for i, arms in enumerate(itertools.permutations(ARMS)):
        for arm in arms:
            if arm == 'context':
                yield arm, 'full', 24
                yield arm, 'window', 512
                yield arm, 'essay0', 96
            else:
                topic = 3 if arm == 'replica3' else 0
                yield arm, f'essay{topic}', 96
                yield arm, f'chart{arm[-1]}', 16
                yield arm, f'essay{topic if i % 2 == 0 else topic+6}', 96


def plan(out):
    return http_holdout.plan(out, sequence)


def exercise(call, out):
    return http_holdout.exercise(call, out, sequence, chart_count=12)


if __name__ == '__main__':
    require(sys.argv[-1] == '--four-replica', 'unknown workload')
    run(*sys.argv[1:-1], study=sys.modules[__name__], candidate_policy='four-uses')
