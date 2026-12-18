"""Audit Small static QKV grids and gate return latency in a qualified warm decode trace."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from inkling2_small_reference import LAYERS


def gate_times(records, fused):
    """Match one gate round trip and one owner preparation per layer in launch order."""
    rows = iter(records)
    totals = defaultdict(list)
    step_width = None
    visits = 0
    for first in rows:
        layer = visits % LAYERS
        together = fused and (layer + 1) % 6 != 0
        # The peer runs a packed scalar projection or a separate gate
        # projection at widths 2/4. The smaller auxiliary grids are omitted.
        group = [first]
        for _ in range(4 if together else 6):
            row = next(rows, None)
            if row is None:
                raise ValueError("Incomplete QKV group")
            group.append(row)
        returns = [r for r in group if r[3] == 'return']
        uploads = [r for r in group if r[3] == 'upload']
        if len(returns) != 1 or len(uploads) != 1:
            raise ValueError("Missing or repeated gate leg")
        _, ready, peer, _, size = returns[0]
        upload, _, owner, _, n = uploads[0]
        width, tail = divmod(size, 27840)
        if (tail or width not in (1, 2, 4) or n != size or {owner, peer} != {0, 1}
                or (layer and width != step_width) or upload < ready):
            raise ValueError("Gate width, devices or dependency changed")
        step_width = width
        local = [r for r in group if r[2] == owner and r[3] != 'upload']
        remote = [r for r in group if r[2] == peer and r[3] != 'return']
        grids = [2048] if together else [256, 256, 1536]
        projections = [r for r in local if r[3] != 'ifn_small_prepare_kv']
        if ([r[4] for r in projections] != grids or len(local) != len(grids) + 1
                or [r[4] for r in remote] != [1740 if width == 1 else 1536]):
            raise ValueError("Unexpected projection layout")
        stop = max(r[1] for r in local)
        if upload < stop or any(r[0] >= r[1] for r in group):
            raise ValueError("Invalid gate timeline")
        if (layer + 1) % 6:
            totals[width].append((sum(r[1] - r[0] for r in projections), max(0, ready - stop), upload - stop))
        visits += 1
    if not visits or visits % LAYERS:
        raise ValueError("Incomplete step")
    result = {}
    for width, samples in totals.items():
        projection, late, gap = (sum(col) / len(samples) / 1000 for col in zip(*samples))
        result[width] = dict(layers=len(samples), projection_us=projection,
                             late_return_us=late, upload_gap_us=gap)
    return result


def analyze(path, fused):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        return gate_times(db.execute("""
            SELECT k.start,k.end,k.deviceId,s.value,k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            WHERE (s.value='ifn_cuda_linear_bf16_nosmem_t_kernel' AND k.gridX IN (256,1536,1740))
               OR s.value IN ('ifn_small_qkv_rows','ifn_small_prepare_kv')
            UNION ALL
            SELECT start,end,deviceId,CASE WHEN copyKind=2 THEN 'return' ELSE 'upload' END,bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes IN (27840,55680,111360)
            AND ((copyKind=2 AND dstKind=1) OR (copyKind=10 AND srcKind=1))
            ORDER BY 1"""), fused)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--fused', action='store_true')
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.fused), indent=2))
