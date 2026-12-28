# SPDX-License-Identifier: Apache-2.0
"""Swap only expert choices between the pinned ordered and wide captures."""
import argparse
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN
from nano_connected import reader, run
from nano_ordered import device_profile
from nano_profile_delta import capture
from nano_real import Recording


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


def verified(path, wide):
    expected = ('8a6abc0cf453712bc59ee6d9ebed6ddfbcc6162e985e6084175ea1bb935adc99' if wide else
                'd3cc975601bfa595653bde991f84dec1990639ca1852de8ee8cd975b763a5eaf')
    rows, digest = capture(path)
    if digest != expected:
        raise ValueError('unexpected wide trace' if wide else 'unexpected ordered trace')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'ordered', 'wide', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--recipient', choices=('ordered', 'wide'), required=True)
    parser.add_argument('--swap', choices=('membership', 'order'),
                        help='omit for unmodified free-running replay')
    args = parser.parse_args()
    wide = args.recipient == 'wide'
    baseline = args.wide if wide else args.ordered
    other = args.ordered if wide else args.wide
    verified(baseline, wide)
    select = fixed_route(verified(other, not wide), args.swap) if args.swap else None
    print('recipient', args.recipient, 'swap', args.swap, flush=True)
    weights = reader(args.root)
    # Differences still fail the comparator even in deliberate counterfactuals.
    with args.output.open('xb') as dest, baseline.open('rb') as src:
        run(weights, PATTERN, Recording(src, dest), device_profile(), independent=True,
            wide=wide, five=True, route_control=select)
