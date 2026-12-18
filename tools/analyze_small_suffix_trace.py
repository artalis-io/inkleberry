"""Measure accepted, rejected and fallback steps on a warm Small NvTX trace."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import (checked_stage_events, device_spans, expert_events,
                                    expert_uploads, stage_activity)
from analyze_small_submit import decode_events, decode_gaps
from compare_small_suffix import PIN, verify_events
from inkling2_small_reference import LAYERS


def classify(steps, fallbacks, decisions):
    spans = []
    remaining = iter(fallbacks)
    for (a, b), (guess, count) in zip(steps, decisions, strict=True):
        if guess < 0:
            x, y = next(remaining, (-1, -1))
            if not a <= x < y <= b:
                raise ValueError("Missing or misplaced scalar fallback")
            label = "scalar"
        else:
            label = "hit" if count == 2 else "reject"
        spans.append((a, b, label))
    if next(remaining, None) is not None:
        raise ValueError("Extra scalar fallback")
    return spans


def partition(spans, activities, experts):
    """Charge overlap to kernels, then expert DMA, then any other transfers."""
    steps = [(a, b) for a, b, _ in spans]
    bounds = steps[0][0], steps[-1][1]
    wall = stage_activity(spans, activities, *bounds)
    kernels = stage_activity(spans, ((a, b) for a, b, _, src, _ in experts if src is None), *bounds)
    if any(r["idle_s"] != r["wall_s"] for r in wall.values() if not r["calls"]):
        raise ValueError("Device work between suffix steps")
    result = {k: dict(r, kernel_s=r["wall_s"] - kernels[k]["idle_s"], expert_bytes=0, exposed_s=0.)
              for k, r in wall.items() if r["calls"]}
    uploads = expert_uploads(steps, ((a, b, src, n) for a, b, _, src, n in experts))
    for (_, _, label), upload in zip(spans, uploads, strict=True):
        row = result[label]
        row["expert_bytes"] += upload["pinned_bytes"] + upload["pageable_bytes"]
        row["exposed_s"] += upload["exposed_s"]
    for row in result.values():
        row["other_copy_s"] = row["wall_s"] - row["kernel_s"] - row["idle_s"] - row["exposed_s"]
        if row["other_copy_s"] < -1e-9:
            raise ValueError("Unreconciled suffix activity")
    return result


def split_steps(spans, posts):
    """Split at each expert callback, including CPU work in surrounding gaps."""
    phases = []
    it = iter(posts)
    for start, end, label in spans:
        for _ in range(LAYERS):
            a, b = next(it, (-1, -1))
            if not start < a < b <= end:
                raise ValueError("Missing or misplaced expert callback")
            phases.extend(((start, a, label + "_front"), (a, b, label + "_experts")))
            start = b
        if start < end:
            phases.append((start, end, label + "_end"))
    if next(it, None) is not None:
        raise ValueError("Extra expert callback")
    return phases


def analyze(path, reference):
    trial = json.loads((path.with_suffix("") / "suffix.json").read_text())
    base = json.loads(reference.read_text())
    for report in (trial, base):
        if any(report[k] != PIN[k] for k in ("checkpoint", "revision", "sha256")):
            raise ValueError("Checkpoint changed")
    if (trial["continuation"] != "suffix4-stripe-v1" or base["continuation"] != "scalar-stripe-v1"
            or len(trial["runs"]) != 2 or trial["prompts"] != base["prompts"][:2]):
        raise ValueError("Expected warm fixed suffix and corresponding scalar inputs")
    for prompt, run, control in zip(trial["prompts"], trial["runs"], base["runs"][:2], strict=True):
        if (len(run["tokens"]) != base["generate"] or run["decode_swap_bytes"] != [0, 0]
                or any(run[k] != control[k] for k in ("tokens", "tc_picks", "prefill_logits_sha256", "logits_sha256"))):
            raise ValueError("Generation differs from scalar or swapped")
        verify_events(prompt, run["tokens"], run["suffix_events"], run["step_seconds"])
    run = trial["runs"][1]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        def ranges(name):
            return list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (name,)))
        steps = ranges("ifn_suffix_step")
        [(start, end)] = ranges("ifn_warm_decode")
        if not steps or not start <= steps[0][0] < steps[-1][1] <= end:
            raise ValueError("Incomplete suffix capture")
        spans = classify(steps, ranges("ifn_scalar_step"), run["suffix_events"])
        interval = steps[0][0], steps[-1][1]
        tiers = run["decode_expert_tiers"]
        events = expert_events(db, interval, staged=True)
        experts = list(checked_stage_events(events, tiers, trial["decode_stage"]["chunk_mib"] << 20))
        rows = partition(spans, device_spans(db, interval), experts)
        if sum(r["expert_bytes"] for r in rows.values()) != sum(t["expert_upload_bytes"] for t in tiers):
            raise ValueError("Missing expert uploads")
        phases = split_steps(spans, sorted(ranges("ifn_stage_experts") + ranges("ifn_stage_decode_post")))
        gaps = decode_gaps(interval, phases, decode_events(db, interval))
        times = stage_activity(phases, device_spans(db, interval), *interval)
        for label, row in rows.items():
            row["phases"] = {}
            for part in ("front", "experts", "end"):
                key = label + "_" + part
                if key in times:
                    row["phases"][part] = dict(times[key], unissued_s=gaps.get(key, {}).get("unissued_ns", 0) / 1e9)
        return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("scalar", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.scalar), indent=2))
