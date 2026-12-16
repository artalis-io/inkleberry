#!/usr/bin/env python3
"""Decompose a 24/24 Small FP32 or striped tensor-core prefill trace by launch geometry."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import re
import sqlite3

from analyze_small_campaign import analyze, replay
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


def kernel_partition(interval, kernels, copies):
    """Partition wall ns by simultaneous kernel types, with and without DMA."""
    start, end = interval
    events = []

    def add(a, b, key):
        if not start <= a <= b <= end:
            raise ValueError("Invalid timeline interval")
        if a < b:
            events.extend(((a, 1, key), (b, -1, key)))

    for a, b, gpu, label in kernels:
        if gpu not in (0, 1):
            raise ValueError("Unexpected device")
        add(a, b, (gpu, label))
    for a, b in copies:
        add(a, b, (-1, ""))
    if start >= end or not events:
        raise ValueError("Empty timeline")

    # Preserve both device identities. Same-device concurrent kernels
    # occupy a single interval, even when two streams run the same op.
    active = Counter()
    cells = Counter()
    previous = start
    events.append((end, 0, (-1, "")))
    events.sort()
    for time, delta, key in events:
        if time > previous:
            names = [set(), set()]
            for gpu, label in active:
                if gpu >= 0:
                    names[gpu].add(label)
            labels = tuple("+".join(sorted(group)) for group in names)
            cells[(*labels, (-1, "") in active)] += time - previous
        active[key] += delta
        if not active[key]:
            del active[key]
        previous = time
    return [dict(gpu0=g0, gpu1=g1, copy=copy, ns=ns)
            for (g0, g1, copy), ns in sorted(cells.items())]


def native_projection(tile, limit, wide):
    """Validate a four-plane tile using the logical row count at scatter."""
    if len(tile) != 8 or any(r[1:3] != tile[0][1:3] for r in tile) or tile[0][1] not in (0, 1):
        raise ValueError("Incomplete native stream")
    count = tile[-1][3]
    if not 1 <= count <= limit:
        raise ValueError("Invalid native tile size")
    padded = (4 * count + 15) // 16 * 16
    for offset, k, final, grid in ((0, 4608, "ifn_native_activate", count * 9),
                                   (4, 2304, "ifn_native_scatter", count)):
        retile, pack, gemm, fold = tile[offset:offset+4]
        blocks = (count + padded - 4 * count) * (k // 16)
        m, n, depth = (64, 64, 256) if offset == 0 else (128, 32, 256)
        if wide and count > 128:
            m, n, depth = 256, 128, 128
        shape = f"nvjet_sm120_oosss_mma_{m}x{n}x{depth}_"
        gemm_grid = (8 * ((padded + n - 1) // n), (4608 // m + 7) // 8)
        if (retile[0] != "ifn_retile" or retile[3:5] != (4608 * k // 4096, 1)
                or pack[0] != "ifn_pack" or pack[3:5] != ((blocks + 255) // 256, 1)
                or not gemm[0].startswith(shape) or not gemm[0].endswith("_vec16_ue4m3_TNNN")
                or gemm[3:5] != gemm_grid
                or fold[0] != final or fold[3:5] != (grid, 1)):
            raise ValueError("Mismatched native projection")
    return count


def tc_projections(rows, n, width=8192, *, timeline=None, native=False, wide=False):
    """Match complete expert projections in stream order, counting MX separately."""
    rows = iter(rows)
    groups = {}
    picks = Counter()
    nv_grid = None

    def record(row, label):
        if timeline is not None:
            timeline.append((row[6], row[6] + row[5], row[1], label))

    for first in rows:
        name, gpu, stream, count, y, gather = first[:6]
        if native and name == "ifn_retile":
            tile = [first, *islice(rows, 7)]
            count = native_projection(tile, min(n, width // 4), wide)
            picks["nvfp4"] += count
            bucket = next(limit for limit in (16, 32, 64, 128, 256, 512, 8192) if count <= limit)
            stat = groups.setdefault(("nvfp4x4", bucket), Counter())
            stat.update(tiles=1, picks=count)
            labels = ("up_retile", "up_pack", "up", "activation", "down_retile", "down_pack", "down", "scatter")
            for label, row in zip(labels, tile, strict=True):
                record(row, "nvfp4x4_" + label)
                stat[label + "_ns"] += row[5]
            continue
        if name in ("ifn_retile", "ifn_pack", "ifn_native_activate", "ifn_native_scatter"):
            raise ValueError("Unexpected native launch")
        if name != "ifn_tc_gather":
            if name.startswith("ifn_tc_") or name == "ifn_mx_expand":
                raise ValueError("Orphaned expert launch")
            record(first, name)
            continue
        if not 1 <= count <= min(n, width, 22016) or y != 1 or gpu not in (0, 1):
            raise ValueError("Invalid expert gather")
        expand, up, activation, contract, down, scatter = [next(rows, ()) for _ in range(6)]
        if any(row[1:3] != (gpu, stream) for row in (expand, up, activation, contract, down, scatter)):
            raise ValueError("Incomplete expert stream")
        if (expand[0], expand[3]) not in (("ifn_tc_unpack", 5184), ("ifn_tc_unpack", 10368),
                                         ("ifn_mx_expand", 10368)):
            raise ValueError("Unexpected expert expansion")
        if (contract[0] != expand[0] or contract[3:5] != (expand[3] // 2, 1) or expand[4] != 1
                or activation[0] != "ifn_tc_swiglu" or activation[3:5] != (9 * count, 1)
                or scatter[0] != "ifn_tc_scatter" or scatter[3:5] != (count, 1)):
            raise ValueError("Mismatched expert pair")
        for gemm in (up, down):
            if (not gemm[0].startswith("nvjet_sm120_hss_mma_64x64x64_")
                    or gemm[3:5] != (8 * ((count + 63) // 64), 9)):
                raise ValueError("Expected fixed single-component SM120 GEMM")
        fmt = "nvfp4" if expand[0] == "ifn_tc_unpack" else "mxfp8"
        if native and fmt == "nvfp4":
            raise ValueError("Unexpected expanded NVFP4 tile")
        if fmt == "nvfp4":
            if nv_grid is not None and nv_grid != expand[3]:
                raise ValueError("Mixed NVFP4 unpack profiles")
            nv_grid = expand[3]
        for op, row in (("gather", first), ("unpack", expand), ("up", up),
                        ("activation", activation), ("unpack", contract),
                        ("down", down), ("scatter", scatter)):
            record(row, fmt + "_" + op)
        picks[fmt] += count
        bucket = next(limit for limit in (16, 32, 64, 128, 256, 512, 8192, 16384, 22016) if count <= limit)
        stat = groups.setdefault((fmt, bucket), Counter())
        stat.update(groups=1, picks=count, gather_ns=gather, up_unpack_ns=expand[5],
                    up_ns=up[5], activation_ns=activation[5], down_unpack_ns=contract[5],
                    down_ns=down[5], scatter_ns=scatter[5])
    if picks != {"nvfp4": n * 40 * 8, "mxfp8": n * 8 * 8}:
        raise ValueError("Incomplete striped expert selections")
    for (fmt, _), stats in groups.items():
        if fmt != "nvfp4x4":
            stats["unpack_up_grid"] = nv_grid if fmt == "nvfp4" else 10368
    return [dict(format=fmt, max_rows=limit, **stats) for (fmt, limit), stats in sorted(groups.items())]


def label_uploads(rows, n, width):
    """Match ifn_small_text.c's layer-major callback order, including a one-row remainder."""
    if width < 3 or n < 2:
        raise ValueError("Invalid grouped prompt dimensions")
    windows = []
    offset = 0
    while offset < n:
        remaining = n - offset
        count = min(remaining, width - (remaining == width + 1))
        windows.append((offset, count))
        offset += count
    if len(rows) != 48 * len(windows):
        raise ValueError("Incomplete Small layer-major upload trace")
    for index, row in enumerate(rows):
        layer, window = divmod(index, len(windows))
        offset, count = windows[window]
        row.update(layer=layer, window=window, offset=offset, positions=count)


def tc_partition(db, interval, arm, n, width, *, native=False, wide=False):
    timeline = []
    arm["tc_groups"] = tc_projections(db.execute("""
        SELECT CASE WHEN s.value GLOB 'nvjet_sm120_oosss_*' THEN d.value ELSE s.value END,
               deviceId,streamId,gridX,gridY,end-start,start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        LEFT JOIN StringIds d ON d.id=k.demangledName
        WHERE start>=? AND end<=? ORDER BY deviceId,streamId,start""", interval),
        n, width, timeline=timeline, native=native, wide=wide)
    cells = kernel_partition(interval, timeline, db.execute("""
        SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=?""", interval))
    totals = Counter()
    for cell in cells:
        if cell["gpu0"] or cell["gpu1"]:
            key = "overlap" if cell["copy"] else "kernel_only"
        else:
            key = "copy_only" if cell["copy"] else "neither"
        totals[key] += cell["ns"]
    if any(abs(totals[k] / 1e9 - v) > 1e-8 for k, v in arm["activity_s"].items()):
        raise ValueError("Kernel partition disagrees with device union")
    arm["kernel_partition"] = cells


def logical_traffic(rows, transfers):
    """Match both reported legs of unmapped peer copies by runtime call."""
    pending = {}
    seen = set()
    totals = Counter(transfers)
    for pid, call, api, gpu, kind, size in rows:
        key = pid, call
        if (key in seen or gpu not in (0, 1) or kind not in (1, 2) or size <= 0
                or not api or not api.startswith(("cudaMemcpyPeer_", "cudaMemcpyPeerAsync_"))):
            raise ValueError("Invalid peer transfer")
        if key not in pending:
            pending[key] = gpu, kind, size
            continue
        if pending.pop(key) != (1 - gpu, 3 - kind, size):
            raise ValueError("Mismatched peer transfer")
        seen.add(key)
        totals["h2d"] -= size
        totals["d2h"] -= size
        totals["peer"] += size
    if pending or min(totals.values(), default=0) < 0:
        raise ValueError("Incomplete peer accounting")
    return dict(totals)


def peer_legs(db, interval):
    return db.execute("""
            SELECT m.globalPid,m.correlationId,s.value,m.deviceId,m.copyKind,m.bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON m.globalPid=(r.globalTid & ~16777215) AND m.correlationId=r.correlationId
            LEFT JOIN StringIds s ON s.id=r.nameId
            WHERE m.start>=? AND m.end<=? AND m.srcKind=2 AND m.dstKind=2 AND m.copyKind IN (1,2) ORDER BY m.start
            """, interval)


def check_stripe_legs(legs, upload):
    """Check one leg order for each striped FP32 sum. Keep physical timings separate."""
    n = upload["positions"]
    owner = int(upload["layer"] >= 24)
    payload = n * 4608 * 4
    expected = [(owner, payload), (owner, n * 17 * 4), (1 - owner, payload)]
    if legs != expected:
        raise ValueError("Unexpected unmapped striped handoff")


def unmapped_traffic(db, interval, arm):
    # Correlate both legs across the entire prompt, including non-expert handoffs.
    totals = logical_traffic(peer_legs(db, interval), arm["transfers"])
    spans = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_stage_experts' "
                       "AND start>=? AND end<=? ORDER BY start", interval)
    copies = iter(db.execute("""
        SELECT start,end,deviceId,bytes,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? AND srcKind=2 AND dstKind=2 AND copyKind IN (1,2) ORDER BY start
        """, interval))
    row = next(copies, None)
    for (start, end), upload in zip(spans, arm["expert_uploads"], strict=True):
        outbound, inbound = [], []
        while row and row[0] < end:
            if row[1] > start:
                if row[0] < start or row[1] > end:
                    raise ValueError("Peer copy crosses expert callback")
                _, _, gpu, size, kind = row
                if kind == 2:
                    outbound.append((gpu, size))
                else:
                    inbound.append((1 - gpu, size))
            row = next(copies, None)
        check_stripe_legs(outbound, upload)
        check_stripe_legs(inbound, upload)
    return totals


def paired_prefill(path, reference):
    """Check and attribute the first warm C/docs pair from the alternating-layer fixture."""
    trial = json.loads((path.with_suffix("") / "interleaved.json").read_text())
    control = json.loads((reference / "interleaved.json").read_text())
    runs, original = trial.pop("runs"), control.pop("runs")
    if (trial != control or trial["tc_interleave"] != "stripe" or not trial["prompt_turnover"]
            or trial["expert_window_rows"] != 8192 or len(runs) != 3 or len(original) != 3
            or list(map(len, trial["prompts"][2:4])) != [8192, 8192]):
        raise ValueError("Expected matched alternating 8K pairs")
    for run, baseline in zip(runs, original):
        if len(run["lanes"]) != 2 or run["swap_bytes"] != [0, 0, 0]:
            raise ValueError("Missing or swapped pair")
        for lane, ref in zip(run["lanes"], baseline["lanes"], strict=True):
            if (lane["schedule"] != "lockstep-48-v1" or lane["schedule"] != ref["schedule"]
                    or any(lane[k] != ref[k] for k in ("tokens", "tc_picks", "prefill_logits_sha256", "logits_sha256"))):
                raise ValueError("Mismatched paired prefill history")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        interval, = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_pair_prefill'")
        arm = analyze(db, interval, prefetch=True)
        arm["logical_bytes"] = logical_traffic(peer_legs(db, interval), arm["transfers"])
        label_uploads(arm["expert_uploads"], 16384, 8192)
        for lane, record in enumerate(runs[1]["lanes"]):
            observed = sum(row["pageable_bytes"] + row["pinned_bytes"] for row in arm["expert_uploads"][lane::2])
            if observed != sum(tier["expert_upload_bytes"] for tier in record["prefill_expert_tiers"]):
                raise ValueError("Prompt upload bytes differ from the lane counters")
        tc_partition(db, interval, arm, 16384, 8192)
        return arm


def breakdown(path, reference, tc=False):
    data = json.loads((reference / "generation.json").read_text())
    unmapped = tc and data.get("cache", {}).get("no_peer_access")
    if unmapped:
        trace = json.loads((path.with_suffix("") / "generation.json").read_text())
        if not trace["cache"]["no_peer_access"] or trace["expert_reduction"] != "stripe-f32-v1":
            raise ValueError("Unmapped stripe trace differs from reference transport")
    if unmapped and data.get("expert_reduction") != "stripe-f32-v1":
        raise ValueError("Expected unmapped FP32 stripe sums")
    turnover = tc and data.get("prompt_turnover") is True
    summary = replay(path, reference, striped=tc and not unmapped, solo_turnover=turnover)
    n, = set(map(len, data["prompts"])) if turnover else map(len, data["prompts"])
    if n < 64 or data["layer_cut"] != 24 or data["prefill_width"] != n or data["generate"] != 1:
        raise ValueError("Expected single-pass 24/24 prefill")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_prompt' ORDER BY start")
        for arm, interval in zip((s for s in summary if s["phase"] == "ifn_prompt"), ranges, strict=True):
            if tc:
                label_uploads(arm["expert_uploads"], n, data["expert_window_rows"])
                if unmapped:
                    arm["logical_bytes"] = unmapped_traffic(db, interval, arm)
                native = data.get("prefill_profile") == "native-nvfp4x4-f32-v1"
                wide = data.get("expert_gemm", {}).get("profile") == "lt-e2m1x4-128-1024col-cut128-nosplit-v1"
                if wide and not native:
                    raise ValueError("Wide native plans require four components")
                tc_partition(db, interval, arm, n, data["expert_window_rows"], native=native, wide=wide)
                continue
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
    parser.add_argument("--tc", action="store_true", help="Striped SM120 expert projections")
    parser.add_argument("--paired-prefill", action="store_true", help="First warm alternating 8K prompt pair")
    args = parser.parse_args()
    if args.paired_prefill:
        print(json.dumps(paired_prefill(args.sqlite, args.reference), indent=2))
        raise SystemExit
    print(json.dumps(breakdown(args.sqlite, args.reference, args.tc), indent=2))
