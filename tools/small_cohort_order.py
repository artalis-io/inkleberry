#!/usr/bin/env python3
"""Offline B=4 and B=8 experiments on cohort membership and execution partners."""
from collections import Counter
from itertools import combinations


PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def partners(prompts):
    """Keep admission fixed. Match the first lane with one of its three peers."""
    if len(prompts) != 4 or any(not p for p in prompts):
        raise ValueError("Expected four nonempty prompts")
    counts = list(map(Counter, prompts))

    def score(order):
        a, b, c, d = (counts[i] for i in order)
        return sum((a & b).values()) + sum((c & d).values())

    return max(PAIRINGS, key=score)


def partition(prompts):
    if len(prompts) != 8 or any(not prompt for prompt in prompts):
        raise ValueError("Expected eight nonempty prompts")
    frequencies = list(map(Counter, prompts))
    overlap = {(i, j): sum((frequencies[i] & frequencies[j]).values())
               for i, j in combinations(range(8), 2)}

    def score(first):
        return sum(count for (i, j), count in overlap.items() if (i in first) == (j in first))

    # Keep the oldest request in the first cohort. Prefer FIFO on ties.
    first = max(((0, *others) for others in combinations(range(1, 8), 3)), key=score)
    return first + tuple(i for i in range(8) if i not in first)


def rotation(prompts, *, warmup=4):
    """Leave the warmup untouched and never carry a request across windows."""
    if warmup not in (4, 8) or len(prompts) < warmup + 8 or (len(prompts) - warmup) % 8:
        raise ValueError("Expected a warmup and complete eight-request windows")
    order = list(range(warmup))
    for start in range(warmup, len(prompts), 8):
        order.extend(start + i for i in partition(prompts[start:start + 8]))
    return order


def lane_routes(trace, run, steps, *, width=4):
    """Recover both halves of each lane and verify the original shared count."""
    from replay_small_stages import account, pair_inputs

    for gpu, stage in enumerate(trace["gpus"]):
        account(stage, gpu, run["decode_expert_tiers"][gpu], width * steps)
    pairs, halves, _ = pair_inputs(trace, run, steps)
    if pairs * 2 != width:
        raise ValueError("Wrong number of independent pairs")
    lanes = []
    shared = 0
    for pair in range(pairs):
        left, right = [], []
        for step in range(steps):
            for device in halves:
                for layer, picks, _ in device[pair, step]:
                    left.append((layer, picks[:8]))
                    right.append((layer, picks[8:]))
                    shared += 16 - len(set(picks))
        lanes.extend((left, right))
    if shared != run["shared_picks"]:
        raise ValueError("Inconsistent original overlap")
    return lanes


def partner_costs(prompts, trace, run, steps):
    """Freeze the recorded post-prefill state and vary just the decode pairs."""
    from replay_small_stages import pair_inputs, replay, resident_bytes

    selected = partners(prompts)
    lanes = lane_routes(trace, run, steps)
    _, _, seeds = pair_inputs(trace, run, steps)
    results = []
    for order in PAIRINGS:
        upload, operands = [], []
        for gpu, stage in enumerate(trace["gpus"]):
            visits = []
            for step in range(steps):
                for a, b in (order[:2], order[2:]):
                    for layer in range(24 * gpu, 24 * (gpu + 1)):
                        index = 48 * step + layer
                        left, x = lanes[a][index]
                        right, y = lanes[b][index]
                        if left != layer or right != layer:
                            raise ValueError("Unexpected stage order")
                        visits.append((layer, x + y, None))
            upload.append(replay(dict(stage, visits=visits), seeds[gpu])["upload"])
            operands.append(sum(resident_bytes(l) * len(set(ids)) for l, ids, _ in visits))
        results.append(dict(order=order, chosen=order == selected, upload=upload, operands=operands))
    return dict(transitions=4 * steps, pairings=results)


def quartet_schedule(costs, initial, window):
    """Choose from completed steps only, breaking ties in favor of the current grouping."""
    if window < 1:
        raise ValueError("Invalid history window")
    history = Counter()
    current = initial
    for i, row in enumerate(costs):
        if i:
            current = min(history, key=lambda order: (history[order], order != current))
        yield current
        history.update(row)
        if i >= window:
            history.subtract(costs[i-window])


def quartet_costs(prompts, trace, run, steps):
    """At each token barrier advance every lane once in two four-row dispatches."""
    from replay_small_stages import pair_inputs, replay, resident_bytes

    initial = partition(prompts)
    lanes = lane_routes(trace, run, steps, width=8)
    _, _, seeds = pair_inputs(trace, run, steps)
    fifo = tuple(range(8))
    groups = list(combinations(fifo, 4))
    orders = [group + tuple(i for i in fifo if i not in group) for group in groups if group[0] == 0]
    costs = []
    for step in range(steps):
        totals = Counter()
        for layer in range(48):
            picks = [lane[step*48+layer][1] for lane in lanes]
            size = resident_bytes(layer)
            for group in groups:
                counts = Counter(e for i in group for e in picks[i])
                # Three rows dispatch a pair and a single. Four use one tile.
                totals[group] += size * (len(counts) + sum(n == 3 for n in counts.values()))
        costs.append({order: totals[order[:4]] + totals[order[4:]] for order in orders})

    def measure(schedule):
        moved = []
        for gpu, stage in enumerate(trace["gpus"]):
            visits = []
            for step, order in enumerate(schedule):
                for group in (order[:4], order[4:]):
                    for layer in range(gpu*24, gpu*24+24):
                        ids = [e for i in group for e in lanes[i][48*step+layer][1]]
                        visits.append((layer, ids, None))
            moved.append(replay(dict(stage, visits=visits), seeds[gpu])["upload"])
        return dict(upload=moved, changes=sum(a != b for a, b in zip(schedule, schedule[1:])),
                    operands=sum(row[key] for row, key in zip(costs, schedule, strict=True)))

    best = min(orders, key=lambda key: sum(row[key] for row in costs))
    arms = dict(fifo=measure([fifo]*steps), prompt=measure([initial]*steps),
                offline_fixed=measure([best]*steps),
                offline_step=measure([min(row, key=row.get) for row in costs]))
    for window in (1, 8, 32):
        arms[f"recent{window}"] = measure(list(quartet_schedule(costs, initial, window)))
    return dict(transitions=steps*8, initial=initial, best=best, arms=arms)


def static_cost(counts, capacity):
    """Future-aware fixed residency with free initial content and transient slots."""
    from analyze_small_pins import select
    from inkling2_small_blocks import resident_bytes

    hot = select(counts, capacity)
    return sum(n * resident_bytes(layer) for (layer, expert), n in counts.items()
               if (layer, expert) not in hot)


def screen(prompts, lanes, capacity):
    """Rank all FIFO-within-cohort partitions by an offline static-cache estimate."""
    if len(lanes) != 8 or len(capacity) != 2:
        raise ValueError("Expected two four-lane cohorts and two GPU budgets")
    demand = {}
    for pair in combinations(range(8), 2):
        left, right = (lanes[i] for i in pair)
        counts = [Counter(), Counter()]
        for (layer, a), (other, b) in zip(left, right, strict=True):
            if layer != other:
                raise ValueError("Mismatched layer")
            counts[layer // 24].update((layer, e) for e in set(a).union(b))
        demand[pair] = counts

    def cost(group):
        return [static_cost(demand[group[:2]][g] + demand[group[2:]][g], n)
                for g, n in enumerate(capacity)]

    outcomes = {}
    for others in combinations(range(1, 8), 3):
        first = (0, *others)
        second = tuple(i for i in range(8) if i not in first)
        outcomes[first + second] = [a + b for a, b in zip(cost(first), cost(second))]
    chosen = partition(prompts)
    return dict(order=chosen, fifo=outcomes[tuple(range(8))], grouped=outcomes[chosen],
                best=min(outcomes.values(), key=sum), worst=max(outcomes.values(), key=sum),
                rank=1 + sum(sum(x) < sum(outcomes[chosen]) for x in outcomes.values()))


def qualified_panel(serial, panel, grouped, *, waves=False, reset=False):
    """Match by original request and include one earlier cohort in second-cohort wait."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
    from inkling2_small_tc_pair import pipeline_summary

    order = rotation(serial["prompts"], warmup=8 if waves else 4)
    if not grouped:
        order = list(range(len(order)))
    if len(serial["runs"]) != len(order):
        raise ValueError("Missing serial reference")
    ref = dict(serial, **{k: [serial[k][i] for i in order] for k in ("runs", "prompts")})
    if panel["prompts"] != ref["prompts"]:
        raise ValueError("Incorrect admission order")
    if waves:
        if len(panel["runs"]) * 8 != len(order) or any(
                run.get("wave_reset", False) is not reset or run.get("decode_wave_steps") != panel["generate"] - 1
                for run in panel["runs"]):
            raise ValueError("Expected complete waves with the requested reset policy")
        report = pipeline_summary(ref, panel, 8, mean_demand=True)
        measured = sorted(range(len(order) - 8), key=order[8:].__getitem__)
        for key in ("ttft", "second_token", "last_token", "first_gap_ms"):
            report["original_" + key] = [report[key][i] for i in measured]
        return report
    if reset:
        raise ValueError("Reset requires full waves")
    report = pipeline_summary(ref, panel, 4)
    queued = {}
    windows = []
    for i in range(1, len(panel["runs"]), 2):
        elapsed = decode = uploaded = 0
        for j in (i, i + 1):
            run = panel["runs"][j]
            for k, lane in enumerate(run["lanes"]):
                request = order[4*j+k]
                queued[request] = elapsed + lane["ttft"]
            elapsed += run["wall_seconds"]
            decode += run["decode_seconds"]
            uploaded += sum(t["expert_upload_bytes"] for t in run["decode_expert_tiers"])
        steps = 8 * (panel["generate"] - 1)
        windows.append(dict(seconds=elapsed, decode_tps=steps / decode, upload_mib=uploaded / steps / 2**20))
    report.update(queued_ttft=[queued[i] for i in range(4, len(order))], windows=windows)
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Stage trace root, or interleaved JSON with --serial")
    parser.add_argument("--serial", type=Path, help="Check live results against original isolated requests")
    parser.add_argument("--grouped", action="store_true", help="Expect the bounded reordered panel")
    parser.add_argument("--quartets", action="store_true", help="Screen B=8 with two synchronized quartets")
    parser.add_argument("--partners", action="store_true", help="Replay three matchings within each warm cohort")
    parser.add_argument("--waves", action="store_true", help="Check shared B=8 prefill and two full decode waves")
    parser.add_argument("--reset", action="store_true", help="Require a score reset between waves")
    args = parser.parse_args()
    if (args.waves and not args.serial) or (args.reset and not args.waves):
        parser.error("--reset requires --waves, and --waves requires --serial")
    if args.quartets and (args.serial or args.partners):
        parser.error("--quartets requires B=8 stage traces alone")
    if args.partners and args.serial:
        parser.error("--partners requires stage traces")
    if args.serial:
        result = qualified_panel(json.loads(args.serial.read_text()), json.loads(args.directory.read_text()),
                                 args.grouped, waves=args.waves, reset=args.reset)
        print(json.dumps(result))
        raise SystemExit
    if args.grouped:
        parser.error("--grouped requires --serial")
    panel = json.loads((args.directory / "protected/pair8192/interleaved.json").read_text())
    if args.partners or args.quartets:
        width, evaluate = (8, quartet_costs) if args.quartets else (4, partner_costs)
        if (len(panel["prompts"]) != width * len(panel["runs"]) or len(panel["runs"]) < 2
                or panel["tc_interleave"] != "stage-pairs" or panel["generate"] < 2):
            parser.error("Expected a warmup and complete cohorts")
        for i, run in enumerate(panel["runs"][1:], 1):
            trace = json.loads((args.directory / f"routes{i}.json").read_text())
            print(json.dumps(evaluate(panel["prompts"][width*i:width*(i+1)], trace, run, panel["generate"] - 1)))
        raise SystemExit
    order = rotation(panel["prompts"])
    if len(order) != 4 * len(panel["runs"]) or panel["tc_interleave"] != "stage-pairs":
        parser.error("Expected complete four-lane panel")
    capacity = [panel["cache"][k] << 20 for k in ("expert_vram_mib", "second_vram_mib")]
    for index in range(1, len(panel["runs"]), 2):
        lanes = []
        for i in (index, index + 1):
            trace = json.loads((args.directory / f"routes{i}.json").read_text())
            lanes.extend(lane_routes(trace, panel["runs"][i], panel["generate"] - 1))
        print(json.dumps(screen(panel["prompts"][4*index:4*index+8], lanes, capacity)), flush=True)
