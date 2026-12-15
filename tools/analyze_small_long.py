#!/usr/bin/env python3
"""Decompose a single-pass 24/24 Small FP32 prefill trace by launch geometry."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

from analyze_small_campaign import replay
from analyze_small_prefill import EXPERT, work


def attention(rows, n):
    """Match the layer-major score/consume order, including a partial final tile."""
    times = Counter()
    rows = iter(rows)
    tiled = None
    for layer in range(48):
        key = "global" if layer % 6 == 5 else "local"
        for start in range(0, n, 32):
            count = min(n - start, 32)
            item = next(rows, None)
            if start == 32 and tiled is None:
                tiled = item is not None and item[0] == "ifn_small_clip_queries"
            end = start + count
            if tiled and end > 32 and (count > 2 or end > 8192):
                first = 0 if key == "global" else max(0, start + 1 - 1024)
                for name, grid in (("clip_queries", (count, 1, 1)),
                                   ("score_tile", ((end - first + 31)//32, 48, (count + 15)//16))):
                    if item is None or item[:5] != ("ifn_small_" + name, layer//24, *grid):
                        raise ValueError("Unexpected tiled attention order or dimensions")
                    times[key + "_" + name] += item[5]
                    item = next(rows, None)
            if item is None or item[:5] != ("ifn_small_attention_state", layer//24, 48, count, 1):
                raise ValueError("Unexpected attention state order or dimensions")
            times[key + "_state"] += item[5]
    if next(rows, None) is not None:
        raise ValueError("Extra attention grids")
    return {k: v / 1e9 for k, v in times.items()}


def projections(rows, n):
    """Each split upload group runs gate/up grids, activation, then matching down grids."""
    times, picks, tiles = Counter(), Counter(), Counter()
    by_device = Counter()
    rows = iter(rows)
    for symbol, gpu, stream, x, y, ns in rows:
        if "ifn_maya_gather(" in symbol:
            if x < 8 or x % 8 or y != 1:
                raise ValueError("Invalid Maya gather")
            times["maya_gather"] += ns
            picks["maya"] += x
            tiles["maya"] += x // 8
            by_device[gpu, "nvfp4"] += x
            for name, a, b, label in (
                ("unpack", 5184, 1, "expand_up"),
                ("exact_mm", 576, x // 8, "up"),
                ("swiglu", 9 * x, 1, "activation"),
                ("unpack", 2592, 1, "expand_down"),
                ("exact_mm", 576, x // 8, "down"),
                ("scatter", x, 1, "scatter"),
            ):
                part = next(rows, None)
                if (not part or "ifn_maya_" + name not in part[0]
                        or part[1:5] != (gpu, stream, a, b)):
                    raise ValueError("Incomplete Maya expert projection")
                times["maya_" + label] += part[5]
            continue
        up = []
        while "ifn_small_exact_expert_linear" in symbol or "ifn_shared_projection" in symbol:
            if "ifn_shared_projection" in symbol:
                if "ifn_shared_projection<(int)1>" not in symbol or x != 1152:
                    raise ValueError("Unexpected shared expert grid")
                fmt, width = "nvfp4", 16
            else:
                match = re.search(r"expert_linear<\(bool\)([01]), \(bool\)1, \(bool\)1, "
                                  r"\(int\)([124])(?:, \(int\)([14]))?>", symbol)
                if not match or x * int(match[3] or 1) != 2304:
                    raise ValueError("Unexpected exact expert grid")
                fmt = "nvfp4" if match[1] == "1" else "mxfp8"
                width = int(match[2])
            if up and (up[-1][1:3] != (gpu, stream) or width >= up[-1][-1] or fmt != up[-1][-2]):
                raise ValueError("Unexpected expert group order")
            times[fmt + "_up"] += ns
            tiles[fmt] += y
            picks[fmt] += width * y
            by_device[gpu, fmt] += width * y
            up.append((symbol, gpu, stream, x, y, fmt, width))
            row = next(rows, None)
            if row is None:
                raise ValueError("Missing expert activation")
            symbol, gpu, stream, x, y, ns = row
        if (not up or "ifn_small_expert_activation" not in symbol or (gpu, stream) != up[0][1:3]
                or x != 18 or y != sum(k[4]*k[-1] for k in up)):
            raise ValueError("Mismatched activation")
        times[fmt + "_activation"] += ns
        for grid in up:
            down = next(rows, None)
            if down is None or down[:5] != grid[:5]:
                raise ValueError("Mismatched down projection")
            times[fmt + "_down"] += down[-1]
    if by_device != {(0, "nvfp4"): n*24*8, (1, "nvfp4"): n*16*8, (1, "mxfp8"): n*8*8}:
        raise ValueError("Incomplete expert selections")
    return dict(seconds={k: v / 1e9 for k, v in times.items()}, picks=picks, tiles=tiles,
                useful_tflops={k: 2 * EXPERT * picks[k] / (times[k+"_up"] + times[k+"_down"]) / 1000
                               for k in picks})


def breakdown(path, reference):
    summary = replay(path, reference)
    data = json.loads((reference / "generation.json").read_text())
    n, = map(len, data["prompts"])
    if n < 64 or data["layer_cut"] != 24 or data["prefill_width"] != n or data["generate"] != 1:
        raise ValueError("Expected single-pass 24/24 prefill")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_prompt' ORDER BY start")
        for arm, interval in zip((s for s in summary if s["phase"] == "ifn_prompt"), ranges, strict=True):
            arm["attention_s"] = attention(db.execute("""
                SELECT s.value,deviceId,gridX,gridY,gridZ,end-start
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE start>=? AND end<=? AND s.value IN
                ('ifn_small_attention_state','ifn_small_clip_queries','ifn_small_score_tile')
                ORDER BY start""", interval), n)
            arm["projections"] = projections(db.execute("""
                SELECT s.value,deviceId,streamId,gridX,gridY,end-start
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
                WHERE start>=? AND end<=? AND (s.value LIKE '%ifn_small_exact_expert_linear<%'
                OR s.value LIKE '%ifn_shared_projection<%'
                OR s.value LIKE '%ifn_maya_%'
                OR s.value LIKE '%ifn_small_expert_activation(%') ORDER BY start""", interval), n)
            arm["body_tflops_per_wall_s"] = work(n) / arm["duration_s"] / 1e12
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(breakdown(args.sqlite, args.reference), indent=2))
