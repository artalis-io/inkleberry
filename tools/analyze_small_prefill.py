#!/usr/bin/env python3
"""Small solo CUDA prefill audit. Reads the qualification report and optionally an Nsight SQLite export."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median

from analyze_small_routes import EXPERT_ELEMENTS as EXPERT, GIB
from inkling2_small_blocks import resident_bytes
from inkling2_small_reference import HIDDEN as WIDTH, VOCAB, PROVENANCE


DENSE = WIDTH * (48 * (3 * 6144 + 2 * 1024 + 768 + 48) + 8 * 64)
ROUTER = WIDTH * 384 * 48
NV, MX = resident_bytes(0), resident_bytes(40)


def work(n):
    # QK and AV, plus the 16-channel relative dot within the local window.
    pairs = n * (n + 1) // 2
    local = pairs - max(0, n - 1024) * max(0, n - 1023) // 2
    attention = 2 * 48 * (256 * (40 * local + 8 * pairs) + 16 * 48 * local)
    return 2 * n * (DENSE + ROUTER + 384 * EXPERT) + attention


def summarize(path):
    report = json.loads((path / "generation.json").read_text())
    tiers = json.loads((path / "device-tiers.json").read_text())
    if any(report.get(k) != v for k, v in PROVENANCE.items()):
        raise ValueError("Unexpected Small reference")
    n, = map(len, report["prompts"])
    runs = report["runs"]
    if (len(runs) < 2 or n % 32 or report["generate"] != 1 or report["layer_cut"] != 24
            or report["prefill_width"] not in (1024, 2048, 4096, 8192)):
        raise ValueError("Expected cold and warm aligned solo prefill with a single prediction")
    if len({(tuple(r["tokens"]), r["logits_sha256"]) for r in runs}) != 1:
        raise ValueError("First token or logit drift across repetitions")
    if tiers["handoff"]["peer_bytes"] != n * len(runs) * 5 * WIDTH * 4:
        raise ValueError("Stage boundary does not match the layer-24 audit")
    tiles = Counter()
    for gpu in tiers["experts"]:
        tiles.update(gpu["prompt_tiles"])
    names = ("single", "pair", "triple", "quad", "five", "six", "seven", "octet")
    if sum(i * tiles[key] for i, key in enumerate(names, 1)) != n * len(runs) * 384:
        raise ValueError("Incomplete expert tile accounting")
    ram = runs[0]["prefill_ram"]
    # NVFP4 alone stores two extra float amax values on the host.
    mx, extra = divmod(ram["pread_bytes"] - ram["misses"] * (NV + 8), MX - NV - 8)
    if extra or not 0 <= mx <= ram["misses"] or ram["evictions"]:
        raise ValueError("Cannot infer unique expert weights from RAM reads")
    unique = ram["pread_bytes"] - 8 * (ram["misses"] - mx)
    ids = " ".join(map(str, report["prompts"][0])) + "\n"
    out = dict(tokens=n, prefill_width=report["prefill_width"], prompt_sha256=hashlib.sha256(ids.encode()).hexdigest(),
               first=runs[0]["tokens"], logits=runs[0]["logits_sha256"],
               unique_bytes=unique, distinct=ram["misses"], mx=mx,
               fill=n * len(runs) * 384 / (8 * tiles.total()), body_flops=work(n))
    for phase, rows in (("cold", runs[:1]), ("warm", runs[1:])):
        data = []
        for r in rows:
            body, ttft = r["prompt_body_seconds"], r["prefill_seconds"]
            if not 0 < body <= ttft or (phase == "warm" and r["prefill_ram"]["misses"]):
                raise ValueError("Bad timers or cold RAM reads during warm pass")
            gpu = r["prefill_expert_tiers"]
            data.append(dict(tok_s=n/body, body_s=body, ttft_s=ttft, useful_tflops=work(n)/body/1e12,
                             upload_gib=sum(g["expert_upload_bytes"] for g in gpu)/GIB,
                             copy_s=sum(g["prompt_copy_ns"] for g in gpu)/1e9,
                             storage_gib=r["prefill_ram"]["process_storage_read_bytes"]/GIB))
        out[phase] = {k: [f([d[k] for d in data]) for f in (median, min, max)] for k in data[0]}
    return out


def attention_times(db, interval, n, span):
    # This audit is sequential, with 48 layers per window, global every sixth.
    rows = db.execute("""
        SELECT gridY,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
        AND s.value='ifn_small_attention_state' ORDER BY k.start""", interval)
    elapsed = Counter()
    # The original probe switched to one query per grid after the
    # first window. Accept either schedule but reject mixed later tiles.
    tail_width = None
    for start in range(0, n, span):
        width = 32 if start == 0 else tail_width
        for layer in range(48):
            key = "global" if layer % 6 == 5 else "local"
            remaining = min(span, n - start)
            while remaining:
                grid, ns = next(rows, (0, 0))
                if width is None:
                    width = tail_width = grid
                if grid not in (1, 32) or grid != width or grid > remaining:
                    raise ValueError("Unexpected attention launch geometry")
                remaining -= grid
                elapsed[key] += ns
    if next(rows, None) is not None:
        raise ValueError("Extra attention launches")
    return {k: v / 1e6 for k, v in elapsed.items()}


def activity_seconds(db, interval):
    # Union across streams and devices. A transfer concurrent with any
    # kernel is overlap, even when the kernel runs on the other GPU.
    end = dict(kernel=interval[0], copy=interval[0], either=interval[0])
    active = Counter()
    for start, stop, kind in db.execute("""
        SELECT start,end,'kernel' FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
        UNION ALL
        SELECT start,end,'copy' FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
        ORDER BY 1""", interval * 2):
        for group in (kind, "either"):
            active[group] += max(0, stop - max(start, end[group]))
            end[group] = max(stop, end[group])
    return dict(kernel_only=(active["either"] - active["copy"]) / 1e9,
                copy_only=(active["either"] - active["kernel"]) / 1e9,
                overlap=(active["kernel"] + active["copy"] - active["either"]) / 1e9,
                neither=(interval[1] - interval[0] - active["either"]) / 1e9)


def trace(path, n, reports, span):
    # Use source memory kind as well as direction. Portable pinned host
    # allocations can appear as copyKind=10 with srcKind=1 on device 1.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_prompt' ORDER BY start"))
        if len(ranges) != 2:
            raise ValueError("Expected two complete ifn_prompt ranges")
        output = []
        for interval, run in zip(ranges, reports, strict=True):
            traffic = Counter()
            for kind, src, dst, size in db.execute("""
                SELECT copyKind,srcKind,dstKind,sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=? GROUP BY 1,2,3""", interval):
                if kind == 1 or (kind == 10 and src == 1 and dst == 2):
                    traffic["h2d"] += size
                elif kind == 2:
                    traffic["d2h"] += size
                elif kind == 10 and src == dst == 2:
                    traffic["peer"] += size
                elif kind == 8:
                    traffic["d2d"] += size
                else:
                    raise ValueError((kind, src, dst))
            if traffic["peer"] != 5 * WIDTH * 4 * n:
                raise ValueError("Missing or unexpected peer transfers")
            # Compare large H2D copy rates across replays. Use summed
            # copy durations, independent of concurrent kernel activity.
            large = [dict(gpu=gpu, src_kind=src, calls=calls, size=size, ns=ns)
                     for gpu, src, calls, size, ns in db.execute("""
                SELECT deviceId,srcKind,count(*),sum(bytes),sum(end-start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
                AND bytes>10000000 AND (copyKind=1 OR (copyKind=10 AND srcKind=1))
                GROUP BY 1,2 ORDER BY 1,2""", interval)]
            kernels = {}
            for name, calls, ns in db.execute("""
                SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
                GROUP BY 1 ORDER BY 3 DESC""", interval):
                kernels[name] = [calls, ns / 1e6]
            # One up grid and one down grid per masked expert range.
            counts = Counter()
            for symbol, tiles in db.execute("""
                SELECT s.value,sum(k.gridY) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.end<=?
                AND s.value LIKE '%ifn_small_mma_linear<%' GROUP BY 1""", interval):
                args = symbol.split("ifn_small_mma_linear<")[1].split(">")[0].split(", ")
                if args[1] != "(int)8" or args[0] not in ("(bool)1", "(bool)0"):
                    raise ValueError("Unexpected MMA profile")
                counts[args[0], args[2]] += tiles
            nv, mx = (counts[fmt, "(bool)0"] for fmt in ("(bool)1", "(bool)0"))
            if not nv or not mx or nv != counts["(bool)1", "(bool)1"] or mx != counts["(bool)0", "(bool)1"]:
                raise ValueError("Incomplete expert up/down trace")
            # Logical traffic from shape and grid, independent of L2 hit rate.
            expert = nv * NV + mx * MX
            dense = 2 * DENSE * (n // 16)
            router_head = 2 * (ROUTER * (n // 8) + WIDTH * VOCAB)
            stages = run["prefill_expert_tiers"]
            uploads = sum(s["expert_upload_bytes"] for s in stages)
            vector = WIDTH * 4
            # The CPU frame goes through both devices. Include it once
            # in each host direction in addition to the peer transfer.
            if traffic["d2h"] != (101 * vector + 48 * 68) * n + 4 * VOCAB:
                raise ValueError("Unexpected output, route or stage traffic")
            base = (117 * n + 1) * vector
            routing = (48 * 8 * n * 4 + 8 * (nv + mx)
                       + 384 * 4 * sum(s["prompt_windows"] for s in stages)
                       + 48 * sum(s["misses"] + s["evictions"] for s in stages))
            remaining = traffic["h2d"] - base - routing - uploads
            mma_ms = kernels["ifn_small_mma_linear"][1]
            if remaining != (11_445_553_152 if not output else 0):
                raise ValueError("Unexpected one-time weight and constant uploads")
            output.append(dict(bytes=dict(traffic), large_h2d=large, calls_ms=kernels, expert_tiles=[nv, mx],
                               body_s=run["prompt_body_seconds"], activity_s=activity_seconds(db, interval),
                               attention_ms=attention_times(db, interval, n, span),
                               mma_tflops=2 * EXPERT * 8 * (nv + mx) / (mma_ms * 1e9),
                               expert_logical_gbs=expert / (mma_ms * 1e6),
                               h2d_parts=dict(activations=base, routing=routing, experts=uploads,
                                              initialization=remaining),
                               logical_weights=[dense, router_head, expert]))
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--traces", type=Path, help="directory with trace<N>.sqlite and matching <N>/ reports")
    args = parser.parse_args()
    for root in args.reports:
        result = summarize(root)
        if args.traces:
            name = str(result["tokens"])
            other = summarize(args.traces / name)
            if any(result[k] != other[k] for k in ("logits", "first", "prompt_sha256", "prefill_width")):
                raise ValueError("Traced and untraced logits differ")
            traced = json.loads((args.traces / name / "generation.json").read_text())
            result["trace"] = trace(args.traces / f"trace{name}.sqlite", result["tokens"],
                                    traced["runs"], result["prefill_width"])
        print(json.dumps(result))
