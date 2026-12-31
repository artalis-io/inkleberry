# SPDX-License-Identifier: Apache-2.0
"""Propagate only the first changed GDP output through ordered CPU replay."""
import argparse
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN
from nano_connected import reader, run
from nano_real import Recording
from nano_ordered import device_profile
from nano_profile_delta import capture


def first_gate(base, donor):
    for key, fields in base.items():
        for name, left in fields.items():
            right = donor[key][name]
            changed = np.flatnonzero(left != right)
            if not changed.size:
                continue
            if name != 'gated' or changed.size != 1:
                raise ValueError('first difference must be a single gated output')
            i = int(changed[0])
            return key, i, left, right[i]
    raise ValueError('identical captures')


def intervention(base, donor):
    key, index, before, after = first_gate(base, donor)
    print('intervention', key, index, float(before[index]), float(after), flush=True)
    order = iter((p, i) for p in range(5) for i, kind in enumerate(PATTERN) if kind == 'M')
    profile = device_profile()
    original = profile.gated

    def gated(*args):
        state, output = original(*args)
        if next(order) == key:
            np.testing.assert_array_equal(output, before)
            output = output.copy()
            output[index] = after
        return state, output

    profile.gated = gated
    return profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'donor', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    base, a = capture(args.ordered)
    donor, b = capture(args.donor)
    print('ordered', a, 'donor', b, flush=True)
    profile = intervention(base, donor)
    weights = reader(args.root)
    # Recording retains the ordinary differential's failure on any miss.
    # A changed trace is evidence for analysis only, never a passing oracle.
    with args.output.open('xb') as dest:
        run(weights, PATTERN, Recording(args.ordered.read_bytes(), dest), profile,
            independent=True, five=True)
