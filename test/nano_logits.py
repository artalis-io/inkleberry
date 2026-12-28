# SPDX-License-Identifier: Apache-2.0
"""Compare unsampled logits. Diagnostics only, no promotion threshold."""
import argparse
import json
from pathlib import Path

import numpy as np

from nano_compare_device import PATTERN, fields


def rows(path, raw=False, *, positions=5):
    offsets = []
    end = 0
    for pos in range(positions):
        for layer, name, size in fields(PATTERN, pos):
            final = layer == 'final' and name == 'logits'
            if final:
                offsets.append((end, size))
            if final or not raw:
                end += size * 4
    with path.open('rb') as stream:
        if stream.seek(0, 2) != end:
            raise ValueError('incorrect logit capture size')
        for offset, size in offsets:
            stream.seek(offset)
            data = np.fromfile(stream, dtype='<f4' if raw else '=f4', count=size)
            if data.size != size:
                raise ValueError('truncated logits')
            yield data.astype(np.float64)


def block_deltas(path, candidate, *, positions=5):
    # Same position-major order as the official decoder layer hooks.
    if path.stat().st_size != positions*40*9216*4:
        raise ValueError('incorrect block file size')
    reference = np.fromfile(path, dtype='<f4').reshape(positions, 40, 9216)
    if not np.isfinite(reference).all():
        raise ValueError('nonfinite block capture')
    with candidate.open('rb') as stream:
        for pos, blocks in enumerate(reference):
            index = 0
            for layer, name, size in fields(PATTERN, pos):
                if name != 'streams':
                    stream.seek(4*size, 1)
                    continue
                actual = np.fromfile(stream, '=f4', count=size)
                if actual.size != 9216 or not np.isfinite(actual).all():
                    raise ValueError('invalid native residual')
                expected = blocks[index].astype(np.float64)
                error = abs(expected-actual)
                changes = np.flatnonzero(error)
                nonzero = expected != 0
                yield dict(position=pos, block=index, layer=layer, changes=int(changes.size),
                           first=int(changes[0]) if changes.size else None,
                           max_abs=float(error.max()), mean_abs=float(error.mean()),
                           max_rel_nonzero=float((error[nonzero]/abs(expected[nonzero])).max(initial=0)),
                           changed_zeros=int(np.count_nonzero(error[~nonzero])))
                index += 1
            if index != len(blocks):
                raise ValueError('incorrect block count')
        if stream.tell() != candidate.stat().st_size:
            raise ValueError('incorrect native trace extent')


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
                        help='rows of 262144 little-endian FP32 logits, no header')
    parser.add_argument('--blocks', type=Path, help='optional official blocks.f32')
    parser.add_argument('--turns', action='store_true', help='26-token normalized conversation')
    args = parser.parse_args()
    positions = 5
    if args.turns:
        from nano_real import TURN_TOKENS
        positions = len(TURN_TOKENS)
    mismatch = None
    if args.blocks:
        for row in block_deltas(args.blocks, args.candidate, positions=positions):
            print(json.dumps(row, allow_nan=False))
            if row['changes'] and mismatch is None:
                mismatch = (row['position'], row['layer'])
    first = None
    for pos, pair in enumerate(zip(rows(args.reference, args.raw_reference, positions=positions),
                                   rows(args.candidate, positions=positions), strict=True)):
        result = describe(*pair)
        print(json.dumps(dict(position=pos, **result), allow_nan=False))
        if first is None and len(set(result['greedy'])) > 1:
            first = pos
    if first is not None:
        raise SystemExit(f'first greedy disagreement at position {first}')
    if mismatch is not None:
        raise SystemExit(f'first residual disagreement at position and layer {mismatch}')
