# SPDX-License-Identifier: Apache-2.0
"""Change one expert sum in a free-running CPU replay of the carry lane."""
import argparse
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN
from nano_connected import reader, run
from nano_ordered import device_profile
from nano_profile_delta import capture
from nano_real import Recording, TURN_TOKENS
from nano_route_rounding import analyze, reductions, stages


def first_sum(base):
    for key, row in base.items():
        if 'ids' not in row:
            continue
        _, _, changed = analyze(row, 0)
        if not len(changed):
            continue
        index, matches = next(stages(row, changed))
        if matches != ['11', '11', '01']:
            raise ValueError('first dispute does not isolate serial addition')
        x = row['individual'].reshape(10, 768)[:, index]
        _, corrected, original = reductions(row['weights'], x)
        if original != row['sum'][index] or original == corrected:
            raise ValueError('invalid sum intervention')
        return key, index, corrected
    raise ValueError('no disputed sum')


class SingleSum:
    def __init__(self, base):
        self.base = base
        self.key, self.index, self.corrected = first_sum(base)
        self.applied = False

    def __call__(self, key, total):
        if key != self.key:
            return total
        if self.applied:
            raise ValueError('repeated intervention')
        np.testing.assert_array_equal(total, self.base[key]['sum'])
        result = total.copy()
        result[self.index] = self.corrected
        self.applied = True
        return result


def fixed_route(base, mode):
    """Hold only membership or also order. Never import weights from the donor."""
    if mode not in ('membership', 'order'):
        raise ValueError('invalid route intervention')

    def select(key, logits, bias, profile):
        ids = base[key]['ids']
        if (ids.shape != (10,) or ids.dtype.kind not in 'ui' or len(set(ids)) != 10
                or min(ids) < 0 or max(ids) >= 512):
            raise ValueError('invalid donor IDs')
        if mode == 'order':
            return ids
        # Preserve current FP32 ranks within the donor set, breaking ties by ID.
        ranks = profile.logistic(logits.astype(np.float32))+bias.astype(np.float32)
        return ids[np.lexsort((ids, -ranks[ids]))]

    return select


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'carry', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--intervene', action='store_true')
    parser.add_argument('--five', action='store_true', help='use the five-position fixture')
    parser.add_argument('--fix', choices=('membership', 'order'))
    args = parser.parse_args()
    if args.fix and not args.intervene:
        parser.error('fixed routes require --intervene')
    base, digest = capture(args.carry, positions=5 if args.five else len(TURN_TOKENS))
    print('carry', digest, flush=True)
    change = SingleSum(base) if args.intervene else None
    if change:
        print('replace', *change.key, change.index, base[change.key]['sum'][change.index],
              change.corrected, flush=True)
    weights = reader(args.root)
    # Keep every comparison against the native capture, including intentional misses.
    with args.output.open('xb') as dest, args.carry.open('rb') as src:
        run(weights, PATTERN, Recording(src, dest), device_profile(), independent=True,
            wide=True, carry=True, five=args.five, turns=not args.five, sum_control=change,
            route_control=fixed_route(base, args.fix) if args.fix else None)
    if change and not change.applied:
        raise ValueError('missing intervention')
