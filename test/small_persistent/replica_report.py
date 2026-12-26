# SPDX-License-Identifier: Apache-2.0
"""S-V15. Verify S-V14 parity across runs and isolate the additional trials."""
import json
from pathlib import Path
import sys

import displacement
import four_report
import http_four
import http_replica
from http_hot import RUNS, require, schedule

BASELINE = 'a2ea024a8d78428b63aea58834d5dc7b1a7aacb232a74a405fb096ccfd158bd2'


def compare_prefix(previous, current, expected):
    calls = requests = 0
    for old, steps, _ in previous:
        new, live, _ = next(current)
        require(all(old[k] == new[k] for k in ('arm', 'key', 'n', 'm', 'signature')),
                'S-V14 request drift')
        for a, b in zip(steps, live, strict=True):
            # Only duration may differ between runs of the same binary.
            require(a[:3] == b[:3] and a[4:] == b[4:], 'S-V14 forward drift')
            calls += 1
        requests += 1
    require(requests == expected, 'S-V14 request count')
    return calls


def report(root, baseline, screen, previous):
    path = previous/'report.json'
    require(displacement.digest(path) == BASELINE, 'S-V14 report drift')
    frozen = json.loads(path.read_text())
    result = four_report.report(root, baseline, screen, http_replica, http_replica.ARMS)
    for key, count in [('charts', len(list(http_four.sequence()))), ('short', len(list(schedule())))]:
        old, new = previous/key, root/key
        require(frozen[key]['providers'] == result[key]['providers'], 'S-V14 binary drift')
        if key == 'charts':
            require((old/'control1/inputs.json').read_bytes() == (new/'control1/inputs.json').read_bytes(),
                    'S-V14 input drift')
        for name in RUNS:
            calls = compare_prefix(displacement.groups(old/name), displacement.groups(new/name), count)
            require(calls == frozen[key]['validation']['calls'], 'S-V14 call count')
        result[key]['validation']['replicated'] = calls
    return result


if __name__ == '__main__':
    _, root, baseline, screen, previous = sys.argv
    evidence = report(Path(root), Path(baseline), Path(screen), Path(previous))
    print(json.dumps(evidence, indent=2))
    require(not any(evidence['charts']['failures'].values()), 'quality failure')
