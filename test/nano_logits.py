# SPDX-License-Identifier: Apache-2.0
"""Compare unsampled five-position logits. Diagnostics only, no promotion threshold."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN, fields


def rows(path, raw=False):
    offsets = []
    end = 0
    for pos in range(5):
        for layer, name, size in fields(PATTERN, pos):
            final = layer == 'final' and name == 'logits'
            if final:
                offsets.append((end, size))
            if final or not raw:
                end += size * 4
    with path.open('rb') as stream:
        if stream.seek(0, 2) != end:
            raise ValueError('incorrect five-position file size')
        for offset, size in offsets:
            stream.seek(offset)
            data = np.fromfile(stream, dtype='<f4' if raw else '=f4', count=size)
            if data.size != size:
                raise ValueError('truncated logits')
            yield data.astype(np.float64)


def describe(ref, candidate):
    if ref.ndim != 1 or ref.shape != candidate.shape or ref.size < 10:
        raise ValueError('incompatible vocabulary')
    ranks = []
    logs = []
    margins = []
    for z in (ref, candidate):
        if not np.isfinite(z).all():
            raise ValueError('nonfinite logits')
        top = np.argsort(-z, kind='stable')[:10]
        ranks.append(top)
        margins.append(float(z[top[0]]-z[top[1]]))
        shifted = z-z.max()
        logs.append(shifted-np.log(np.exp(shifted).sum()))
    a, b = ranks
    delta = abs(ref-candidate)
    nonzero = ref != 0
    return dict(greedy=[int(a[0]), int(b[0])], margins=margins,
                overlap=len(set(a) & set(b)), ordered_matches=int((a == b).sum()),
                max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                max_rel_nonzero=float((delta[nonzero]/abs(ref[nonzero])).max(initial=0)),
                changed_zeros=int(np.count_nonzero(delta[~nonzero])),
                kl=float(np.exp(logs[0]) @ (logs[0]-logs[1])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--raw-reference', action='store_true',
                        help='five rows of 262144 little-endian FP32 logits, no header')
    args = parser.parse_args()
    first = None
    for pos, pair in enumerate(zip(rows(args.reference, args.raw_reference),
                                   rows(args.candidate), strict=True)):
        result = describe(*pair)
        print(json.dumps(dict(position=pos, **result), allow_nan=False))
        if first is None and len(set(result['greedy'])) > 1:
            first = pos
    if first is not None:
        raise SystemExit(f'first greedy disagreement at position {first}')
