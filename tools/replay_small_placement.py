#!/usr/bin/env python3
"""Replay Small prompt windows on byte-limited LRUs. No model or engine dependency."""
import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_routes import Cache
from inkling2_small_blocks import resident_bytes


def windows(path, rows):
    """Only a single complete layer-major span of aligned windows is valid."""
    if rows < 1024 or rows % 1024:
        raise ValueError("Expected complete 1024-row windows")
    with path.open() as stream:
        for layer in range(48):
            for _ in range(rows // 1024):
                record = json.loads(next(stream, "null"))
                if not record or record[0] != layer or len(record[1]) != 8192:
                    raise ValueError("Incomplete or out-of-order prompt capture")
                picks = record[1]
                for i in range(0, len(picks), 8):
                    group = picks[i:i+8]
                    if (any(type(x) is not int or not 0 <= x < 384 for x in group)
                            or group != sorted(set(group))):
                        raise ValueError("Invalid ordered top-eight route")
                yield layer, picks
        if next(stream, None) is not None:
            raise ValueError("Trailing prompt data")


def placement(training):
    counts = [Counter() for _ in range(48)]
    for layer, picks in training:
        counts[layer].update(picks)
    plans = {name: [] for name in ("layer", "stripe", "balanced")}
    for layer, count in enumerate(counts):
        plans["layer"].append([int(layer >= 24)] * 384)
        plans["stripe"].append([i % 2 for i in range(384)])
        # Exactly 192 slots per device. Assign the heavier of each pair
        # to the lighter cumulative bin using development observations only.
        order = sorted(range(384), key=lambda i: (-count[i], i))
        owners = [0] * 384
        load = [0, 0]
        for a, b in zip(order[::2], order[1::2], strict=True):
            owner = int(load[0] > load[1])
            owners[a], owners[b] = owner, 1-owner
            load[owner] += count[a]
            load[1-owner] += count[b]
        plans["balanced"].append(owners)
    return plans


def replay(trace, owners, budgets, *, caches=None):
    if caches is None:
        caches = [Cache(n, resident_bytes) for n in budgets]
    elif [c.budget for c in caches] != budgets or any(c.entries or c.miss_bytes for c in caches):
        raise ValueError("Expected empty matching caches")
    picks = [0, 0]
    critical_picks = critical_bytes = peer = 0
    peak = [0, 0]
    for layer, ids in trace:
        before = [cache.miss_bytes for cache in caches]
        counts = [0, 0]
        for expert in ids:
            gpu = owners[layer][expert]
            caches[gpu].access((layer, expert))
            counts[gpu] += 1
        if any((layer, e) not in caches[owners[layer][e]].entries for e in set(ids)):
            raise ValueError("Insufficient budget for one active window")
        for i, cache in enumerate(caches):
            peak[i] = max(peak[i], cache.bytes)
            picks[i] += counts[i]
        critical_picks += max(counts)
        critical_bytes += max(c.miss_bytes - b for c, b in zip(caches, before, strict=True))
        remote = counts[int(layer < 24)]
        if remote:
            # One full hidden input per row and one returned vector per remote pick.
            peer += (len(ids)//8 + remote) * 4608 * 4
    return dict(picks=picks, sum_window_max_picks=critical_picks, peer_payload=peer,
                uploaded=[c.miss_bytes for c in caches], sum_window_max_upload=critical_bytes,
                peak=peak, evictions=[c.evictions for c in caches])


def transition(caches, steps, owners, *, policy="reload"):
    """Continue loaded LRUs in token order. Optionally move wrong-device hits over P2P."""
    if policy not in ("reload", "migrate", "borrow"):
        raise ValueError("Unknown placement handoff")
    rows = []
    for layers in steps:
        if len(layers) != 48 or any(len(ids) != 8 for ids in layers):
            raise ValueError("Incomplete continuation")
        upload = [0, 0]
        wrong = peer = active = hits = moved = 0
        for layer, ids in enumerate(layers):
            remote = 0
            assigned = []
            for expert in ids:
                gpu = owners[layer][expert]
                key = layer, expert
                size = resident_bytes(layer)
                active += size
                source = None
                if key in caches[gpu].entries:
                    hits += 1
                elif key in caches[1-gpu].entries:
                    wrong += size
                    if policy == "borrow":
                        # Only use a peer for this expert while it remains cached.
                        gpu = 1-gpu
                        hits += 1
                    elif policy == "migrate":
                        source = caches[1-gpu]
                        moved += size
                    else:
                        upload[gpu] += size
                else:
                    upload[gpu] += size
                caches[gpu].access(key)
                if source is not None:
                    source.bytes -= source.entries.pop(key)
                remote += gpu != int(layer >= 24)
                assigned.append((gpu, key))
            if any(key not in caches[gpu].entries for gpu, key in assigned):
                raise ValueError("Insufficient budget for one decode layer")
            if remote:
                peer += (1 + remote) * 4608 * 4
        rows.append(dict(upload=sum(upload), gpu0=upload[0], gpu1=upload[1],
                         wrong_device=wrong, hits=hits, active=active, peer=peer, moved=moved))
    return rows


def handoff(trace, plans, budgets):
    """Reserve the final window per layer as a fixed, teacher-forced continuation."""
    from copy import deepcopy
    groups = [[] for _ in range(48)]
    for layer, picks in trace:
        groups[layer].append(picks)
    if len({len(g) for g in groups}) != 1 or len(groups[0]) < 2:
        raise ValueError("Expected a complete prompt and continuation")
    tail = [group.pop() for group in groups]
    steps = [[picks[i:i+8] for picks in tail] for i in range(0, 8192, 8)]
    prefix = [(layer, ids) for layer, group in enumerate(groups) for ids in group]
    for prefill in ("layer", "stripe"):
        caches = [Cache(n, resident_bytes) for n in budgets]
        start = replay(prefix, plans[prefill], budgets, caches=caches)
        modes = ("layer", "migrate", "borrow", "stripe") if prefill == "stripe" else ("layer",)
        for decode in modes:
            target = plans["stripe" if decode == "stripe" else "layer"]
            rows = transition(deepcopy(caches), steps, target, policy=decode if decode in ("migrate", "borrow") else "reload")
            yield dict(prefill=prefill, decode=decode, prefix_upload=start["uploaded"], steps=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("held", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--handoff", action="store_true", help="Also replay final 1024 rows in token order")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--vram-mib", nargs=2, type=int, default=[75776, 81920])
    args = parser.parse_args()
    traces = {k: list(windows(p, args.rows)) for k, p in (("dev", args.dev), ("held", args.held))}
    plans = placement(traces["dev"])
    args.out.mkdir()
    for name, trace in traces.items():
        if args.handoff:
            with (args.out / (name + "-handoff.json")).open("x") as f:
                json.dump(list(handoff(trace, plans, [n << 20 for n in args.vram_mib])), f)
        with (args.out / (name + ".txt")).open("x") as f:
            for layer, ids in trace:
                print(layer, *ids, file=f)
        for policy, owners in plans.items():
            print(json.dumps(dict(suite=name, policy=policy,
                                  **replay(trace, owners, [n << 20 for n in args.vram_mib]))))
    for policy, owners in plans.items():
        with (args.out / (policy + ".map")).open("x") as f:
            for assignments in owners:
                print(*assignments, file=f)


if __name__ == "__main__":
    main()
