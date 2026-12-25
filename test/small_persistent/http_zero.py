# SPDX-License-Identifier: Apache-2.0
"""S-V12. Run under qualify-vision.sh with the diagnostic zero-cap provider."""
import sys

import http_holdout
from http_hot import require, run


def sequence():
    # Keep the entire S-V11 history intact. Collect a separate six paired
    # trials per flagged chart, balancing order and follow-up type.
    yield from http_holdout.sequence()
    for i in range(6):
        for j in ((1, 3) if i % 2 == 0 else (3, 1)):
            arm = f'focus{j}'
            yield arm, f'essay{j}', 96
            yield arm, f'chart{j}', 16
            yield arm, f'essay{j if i % 2 == 0 else j+6}', 96


def plan(out):
    return http_holdout.plan(out, sequence)


def exercise(call, out):
    return http_holdout.exercise(call, out, sequence)


if __name__ == '__main__':
    require(sys.argv[-1] in ('--zero-charts', '--zero-short'), 'unknown workload')
    study = sys.modules[__name__] if sys.argv[-1] == '--zero-charts' else None
    run(*sys.argv[1:-1], study=study, candidate_policy='absent-cap-0')
