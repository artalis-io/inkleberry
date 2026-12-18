#!/usr/bin/env python3
"""Measure early Small router estimates against actual missing expert bytes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from inkling2_small_blocks import resident_bytes


def measure(rows, prompt, steps, uploads):
    """Use the frozen target-layer directory. Do not feed forecasts into eviction."""
    if steps < 1 or len(rows) != steps * 48:
        raise ValueError("Incomplete scalar trace")
    stats = Counter()
    devices = [0, 0]
    for i, (layer, position, flags, actual, check, zero, last, prior) in enumerate(rows):
        if (layer, position) != (i % 48, prompt + i // 48):
            raise ValueError("Wrong layer or position")
        live = int(flags, 16)
        if not 0 <= live < 1 << 384:
            raise ValueError("Invalid live mask")
        for picks in (actual, check, zero, last, prior):
            if len(picks) != 8 or len(set(picks)) != 8 or not all(type(e) is int and 0 <= e < 384 for e in picks):
                raise ValueError("Invalid route")
        if i < 48 and zero != last:
            raise ValueError("Prior attention leaked across requests")
        size = resident_bytes(layer)
        missing = {e for e in actual if not live >> e & 1}
        for e in missing:
            devices[e % 2] += size
        stats["missing"] += len(missing) * size
        # Dispatch orders selected IDs for reduction. The shadow router
        # returns scores in rank order, so only membership is comparable.
        if actual != sorted(actual):
            raise ValueError("Unexpected scalar reduction order")
        stats["set_changes"] += set(check) != set(actual)
        agreement = [e for e in zero if e in last]
        for label, picks in (("zero", zero), ("last", last), ("prior", prior), ("agree", agreement)):
            # Layer zero has no preceding layer from which to issue a copy.
            if label == "prior" and not layer:
                continue
            stats[label + "_overlap"] += len(set(picks).intersection(actual))
            for k in (1, 4, 8):
                guess = {e for e in picks[:k] if not live >> e & 1}
                prefix = f"{label}_{k}_"
                stats[prefix + "useful"] += size * len(guess & missing)
                stats[prefix + "extra"] += size * len(guess - missing)
    if devices != uploads:
        raise ValueError("Forecast mask does not reconcile with per-device traffic")
    stats["steps"] = steps
    return stats


def deadlines(rows, attention, post, visits):
    """Estimate banks and partial bytes by post entry at ideal 53.55 GiB/s per GPU.

    Input rows must already pass measure(). Visit counts come from a
    separate matched Nsight capture. Discard mismatches on either GPU.
    """
    counts = Counter()
    for i, (row, att, target) in enumerate(zip(rows, attention, post, strict=True)):
        layer, _, flags, actual, _, zero, last, prior = row
        start = post[i-1] if layer else None
        if not (0 <= att < target and (not i or post[i-1] < att)):
            raise ValueError("Invalid attention or post timeline")
        live = int(flags, 16)
        size = resident_bytes(layer)
        missing = {e for e in actual if not live >> e & 1}
        split = tuple(sum(e % 2 == g for e in missing) for g in range(2))
        if split != visits.get((i // 48, layer), (0, 0)):
            counts["excluded"] += 1
            counts["excluded_bytes"] += size * len(missing)
            continue
        counts["matched_bytes"] += size * len(missing)
        for tag, picks, release in (("oracle", actual, att), ("early_oracle", actual, start),
                                    ("prior", prior, start), ("zero", zero, att), ("last", last, att),
                                    ("agree", [e for e in zero if e in last], att)):
            if release is None:
                continue
            available = (target - release) * 5355 * (1 << 30) // (100 * 10**9)
            slots, partial = divmod(available, size)
            for gpu in (0, 1):
                eligible = [e for e in picks if e % 2 == gpu and not live >> e & 1]
                sent = eligible[:slots]
                if partial and slots < len(eligible):
                    kind = "_partial_useful" if eligible[slots] in missing else "_partial_extra"
                    counts[tag + kind] += partial
                counts[tag + "_useful"] += size * len(missing.intersection(sent))
                counts[tag + "_extra"] += size * len(set(sent) - missing)
    return counts


def timeline(path, schedule, rows):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        def starts(label):
            return [r[0] for r in db.execute("SELECT start FROM NVTX_EVENTS WHERE text=? ORDER BY start",
                                             ("ifn_stage_" + label,))]
        visits = {}
        for line in schedule.read_text().splitlines():
            step, layer, left, right = map(int, line.split())
            if (not 0 <= step < len(rows) // 48 or not 0 <= layer < 48 or (step, layer) in visits
                    or min(left, right) < 0 or not 1 <= left + right <= 8):
                raise ValueError("Invalid trace upload schedule")
            visits[step, layer] = left, right
        return deadlines(rows, starts("device_attention"), starts("decode_post"), visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prompt", type=int)
    parser.add_argument("--timing", type=Path, nargs=2, metavar=("SQLITE", "VISITS"),
                        help="First fresh prompt trace and its analyze_small_link.py export")
    args = parser.parse_args()
    runs = json.loads((args.directory / "generation.json").read_text())["runs"]
    if len(runs) != 7:
        parser.error("Expected startup plus six fresh requests")
    for i, run in enumerate(runs):
        data = json.loads((args.directory / f"forecast-{i}.json").read_text())
        uploads = [t["expert_upload_bytes"] for t in run["decode_expert_tiers"]]
        stats = measure(data, args.prompt, len(run["tokens"]) - 1, uploads)
        if args.timing and i == 1:
            stats["timing"] = timeline(*args.timing, data)
        print(json.dumps(stats))
