#!/usr/bin/env python3
"""How much Small upload traffic can a fixed set of pinned sources cover?"""
import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_pinning import select_sources
from inkling2_small_blocks import resident_bytes
from replay_small_admission import Slots
from replay_small_placement import placement
from replay_small_turnover import load, phase


def coverage(first, training, demand, budget):
    """Bound each phase independently. Fractional selection can split an expert."""
    if budget < 0:
        raise ValueError("Negative pin budget")
    remaining = budget
    upper = 0
    for key, count in demand.most_common():
        take = min(remaining, resident_bytes(key[0]))
        upper += take * count
        remaining -= take
        if not remaining:
            break

    def covered(keys):
        return sum(demand[k] * resident_bytes(k[0]) for k in keys)

    return dict(upload=covered(demand), first=covered(first),
                trained=covered(select_sources(training, budget)), upper=upper)


def link_times(groups, first, trained, owners):
    """Illustrative seconds at independent single-card rates with a layer barrier."""
    totals = Counter()
    for keys in groups:
        cost = {name: [0., 0.] for name in ("pageable", "first", "trained", "pinned")}
        for key in keys:
            layer, expert = key
            gpu = owners[layer][expert]
            gib = resident_bytes(layer) / (1 << 30)
            slow, fast = gib / 27.54, gib / 53.55
            cost["pageable"][gpu] += slow
            cost["first"][gpu] += fast if key in first else slow
            cost["trained"][gpu] += fast if key in trained else slow
            cost["pinned"][gpu] += fast
        for name, per_gpu in cost.items():
            totals[name] += max(per_gpu)
    return dict(totals)


def replay(lanes, owners, budgets, policy, width, pin, *, capture=None):
    """Train once on cohort zero. The first-fit arm uses only source arrival order."""
    first = set()
    groups = {"prefill": [], "decode": []}
    remaining = [pin//2, pin-pin//2]

    def observe(key, prompt):
        size = resident_bytes(key[0])
        bank = int(key[0] >= 24)
        if key not in first and size <= remaining[bank]:
            first.add(key)
            remaining[bank] -= size
        name = "prefill" if prompt else "decode"
        counts[name][key] += 1
        # Intervening layers can have zero uploads. phase() marks each
        # nonempty group through a separate callback below.
        groups[name][-1].append(key)

    counts = dict(prefill=Counter(), decode=Counter())
    caches = [Slots(n, policy, on_upload=observe) for n in budgets]
    history = []

    def measure(steps, prompt):
        name = "prefill" if prompt else "decode"
        return phase(caches, owners, steps, width, prompt,
                     on_layer=lambda: groups[name].append([]))

    for start in range(0, len(lanes), 4):
        cohort = lanes[start:start+4]
        if len(cohort) != 4:
            raise ValueError("Incomplete turnover cohort")
        for cache in caches:
            cache.boundary()
        prompts, decode = zip(*cohort, strict=True)
        history.append(dict(cohort=start//4,
                            prefill=measure([prompts], True),
                            decode=measure(zip(*decode, strict=True), False)))
        if start == 0:
            training = counts["prefill"] + counts["decode"]
            groups = {"prefill": [], "decode": []}
            counts = dict(prefill=Counter(), decode=Counter())
    if len(history) < 2:
        raise ValueError("No validation cohort")
    result = {}
    for key, demand in counts.items():
        row = coverage(first, training, demand, pin)
        total = sum(r[key]["gpu0"] + r[key]["gpu1"] for r in history[1:])
        if row["upload"] != total or max(row["first"], row["trained"]) > row["upper"]:
            raise ValueError("Invalid source accounting")
        times = link_times(groups[key], first, select_sources(training, pin), owners)
        critical = sum(r[key]["critical"] for r in history[1:])
        if abs(times["pinned"] * 53.55 - critical / (1 << 30)) > 1e-6:
            raise ValueError("Critical traffic replay mismatch")
        result[key] = dict(row, link_seconds=times)
    if capture is not None:
        trained = select_sources(training, pin)
        for group in groups["decode"]:
            capture.append([owners[l][e] + 2*((l, e) in first) + 4*((l, e) in trained)
                            for l, e in group])
    return result, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("traffic", type=Path)
    parser.add_argument("--pin-mib", type=int, default=61432)
    parser.add_argument("--capture-stripe", type=Path, help="Write B4 reset decode upload masks")
    args = parser.parse_args()
    masks = []
    lanes = load(args.capture, args.reference)
    plans = placement([])
    expected = {(policy, owner, width) for policy in ("lru", "reset")
                for owner in ("stripe", "layer") for width in (1, 4)}
    results = []
    for line in args.traffic.read_text().splitlines():
        arm = json.loads(line)
        width = arm["prefill_width"]
        if width != arm["decode_width"] or width not in (1, 4):
            continue
        expected.remove((arm["policy"], arm["owners"], width))
        result, history = replay(lanes, plans[arm["owners"]], arm["budgets"],
                                 arm["policy"], width, args.pin_mib << 20,
                                 capture=masks if (arm["policy"], arm["owners"], width)
                                 == ("reset", "stripe", 4) and args.capture_stripe else None)
        if json.loads(json.dumps(history)) != arm.pop("rows"):
            raise ValueError("Traffic replay mismatch")
        results.append(dict(**arm, pin_mib=args.pin_mib, **result))
    if expected:
        raise ValueError("Incomplete traffic controls")
    if args.capture_stripe:
        if len(masks) != 6*127*48:
            raise ValueError("Incomplete decode upload schedule")
        with args.capture_stripe.open("x") as output:
            for i, mask in enumerate(masks):
                print(i, len(mask), *mask, file=output)
    for row in results:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
