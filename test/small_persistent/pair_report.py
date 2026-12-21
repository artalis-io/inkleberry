# SPDX-License-Identifier: Apache-2.0
"""Summarize a completed native pair run. Token and logit checks run inside C."""
from itertools import product
from statistics import median
from math import ceil, isclose, isfinite
from pathlib import Path
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def scan_summary(arms, mode):
    # The two orders share prompts. Resample whole fixture pairs, keeping both
    # directions and both neighbouring controls together (3**3 resamples).
    for metric in arms[0][0]:
        rows = [[p[metric] for p in arm] for arm in arms]
        for name, row in zip(("before", mode, "after"), rows):
            print(metric, name, "median/min/max", *(round(f(row), 3) for f in (median, min, max)))
        changes = [100 * (2*b/(a+c) - 1) for a,b,c in zip(*rows)]
        estimates = sorted(median(changes[2*k+i] for k in sample for i in (0, 1))
                           for sample in product(range(3), repeat=3))
        print(metric, "paired % median and cluster bootstrap range",
              *(round(v, 2) for v in (median(changes), estimates[0], estimates[-1])))


def check_turnover(fields, requests, first, *, dynamic=False, aging=False):
    # Reconstruct the FIFO independently. A completed ticket never emits again.
    active = {}
    delivered = [0] * len(requests)
    cancels = ({1: 177} if first else {}) if dynamic else {2: 5, 4: 11}
    queue = dynamic and len(requests) == 6
    if queue:
        cancels = {1+first: 130+first}
    advances, survivor = [], []
    paired = ages = 0

    def advance():
        nonlocal paired, ages
        if not dynamic:
            return
        paired += 1
        if aging and paired > 1 and (paired - 1) % 128 == 0:
            ages += 1
        event = fields("pair", "ms", "aged")
        require(int(event["pair"]) == paired and int(event["aged"]) == ages
                and float(event["ms"]) > 0, event)
        advances.append(float(event["ms"]))

    arrivals, borrowed, resets, ordinary = [], [], [], []

    def emit(slot, layer=0):
        index = active[slot]
        if layer:
            item = fields("yield", "interval_ms")
            require(int(item["yield"]) == layer, item)
        item = fields("request", "token", "borrowed", "gap_ms")
        delivered[index] += 1
        require(int(item["request"]) == index and int(item["token"]) == delivered[index]
                and int(item["borrowed"]) == bool(layer), item)
        gaps = arrivals if delivered[index] == 1 else borrowed if layer else ordinary
        gaps.append(float(item["gap_ms"]))
        if index == 0 and delivered[index] > 1:
            survivor.append(gaps[-1])
        if delivered[index] == cancels.get(index, requests[index][1]):
            done = fields("retired", "cancelled", "reset_ms")
            require(int(done["retired"]) == index and int(done["cancelled"]) == (index in cancels), done)
            resets.append(float(done["reset_ms"]))
            del active[slot]

    for index, (length, count) in enumerate(requests):
        while len(active) == 2:
            advance()
            emit(0)
            emit(1)
        paired = 0
        slot = first if first not in active else 1-first
        event = fields("admit", "slot", "prompt", "budget")
        require([int(event[k]) for k in ("admit", "slot", "prompt", "budget")]
                == [index, slot, length, count], event)
        for layer in range(1, 48):
            if not active:
                break
            emit(1-slot, layer)
        active[slot] = index
        emit(slot)
    while active:
        if len(active) == 2:
            advance()
        for slot in sorted(active):
            emit(slot)
    refill = max(arrivals[2:]) if queue else arrivals[-1]
    print("first slot", first, "delivered", delivered)
    for name, gaps in (("admission", arrivals), ("borrowed", borrowed),
                       ("other", ordinary), ("retirement", resets)):
        gaps.sort()
        print(name, len(gaps), "ms p50/p95/max",
              *(round(gaps[ceil(len(gaps)*q)-1], 3) for q in (.5, .95, 1)))

    if dynamic:
        totals = fields("paired_seconds", "paired_bytes")
        wall = fields("total_seconds", "total_bytes")
        seconds = float(totals["paired_seconds"])
        if queue:
            require(delivered == [512, 130, 131, 41, 384, 256], delivered)
            require(len(advances) == 578 and len(borrowed) == 235 and ages == 3*aging, ages)
        else:
            require(len(advances) == 417 and delivered == [512, 177, 256] and len(borrowed) == 94, delivered)
        require(isclose(sum(advances), seconds*1000, abs_tol=.001), totals)
        require(0 < seconds < float(wall["total_seconds"])
                and 0 < int(totals["paired_bytes"]) < int(wall["total_bytes"]), wall)
        require(min(arrivals + borrowed + ordinary) > 0, "missing delivery interval")
        advances.sort()
        return dict(rate=2*len(advances)/seconds, delivered_rate=sum(delivered)/float(wall["total_seconds"]),
                    p95_ms=advances[ceil(.95*len(advances))-1], p99_ms=advances[ceil(.99*len(advances))-1],
                    refill_ms=refill, survivor_max_ms=max(survivor),
                    paired_GiB=int(totals["paired_bytes"])/2**30,
                    all_GiB=int(wall["total_bytes"])/2**30, total_s=float(wall["total_seconds"]))


def check_flow(fields, slot, early):
    def expect(**expected):
        row = fields(*expected)
        require(all(v is None or int(row[k]) == v for k, v in expected.items()), row)
        return row

    def emit(req, token, layer=0):
        if layer:
            expect(**{"yield": layer, "interval_ms": None})
        expect(request=req, token=token, borrowed=int(bool(layer)), gap_ms=None)
        if (req, token) in ((5, 60), (6, 12)):
            expect(retired=req, cancelled=0, reset_ms=None)

    expect(slot=slot, early=early)
    expect(admit=4, slot=slot, prompt=47, budget=12)
    for i in range(11):
        emit(4, i+1, i)
    emit(5, 1)
    expect(admit=6, slot=slot, prompt=8192, budget=12)
    for i in range(1, 48):
        emit(5, i+1, i)
    emit(6, 1)
    row = fields("cancel_ms", "idle_ms", "outer_ms", "queued_ms")
    idle, outer, queued = (float(row[k]) for k in ("idle_ms", "outer_ms", "queued_ms"))
    require(0 < max(idle, outer) < queued and (idle < outer) == bool(early), row)
    for i in range(49, 53):
        emit(5, i)
    emit(6, 2)
    for i in range(3, 13):
        for lane in (0, 1):
            if lane == slot:
                emit(6, i)
            elif i <= 10:
                emit(5, i+50)
    print("slot", slot, "early", early, row)


def summarize(path, mode="pair"):
    aging = mode in ("aging", "wide-aging")
    interference = aging or mode in ("interference", "wide-interference")
    queue = mode in ("queue-0", "queue-1", "queue-2")
    dynamic = queue or mode in ("dynamic-0", "dynamic-1", "dynamic-2")
    require(dynamic or interference or mode in ("pair", "wide", "routes", "wide-routes", "generation", "mixed", "retention",
                                      "serial", "capture", "scan", "restore", "turnover",
                                      "flow", "packed"), mode)
    study = interference or mode in ("serial", "retention", "scan", "restore")
    lines = iter(Path(path).read_text().splitlines())

    def fields(*keys):
        row = dict(part.split("=", 1) for part in next(lines).split())
        require(set(row) == set(keys), row)
        require(all(isfinite(float(v)) and float(v) >= 0 for v in row.values()), row)
        return row

    def panel(label, members, restore=False):
        prefill = 0.0
        for length, _ in members:
            prompt = fields("prompt", "seconds")
            require(int(prompt["prompt"]) == length, prompt)
            prefill += float(prompt["seconds"])
            require(float(prompt["seconds"]) > 0, prompt)
        restored = 0
        if restore:
            event = fields("restore_s", "gpu0", "gpu1")
            seconds = float(event["restore_s"])
            sizes = [int(event[key]) for key in ("gpu0", "gpu1")]
            require(0 < seconds <= float(prompt["seconds"]) + .001, event)
            require(all(0 <= size <= 2**31 for size in sizes), event)
            restored = sum(sizes)
            require(restored > 0, "inactive restoration")
            print("  restoration seconds/GiB", seconds, restored / 2**30)
        if study:
            uploaded = int(fields("prompt_uploaded")["prompt_uploaded"])
            if interference or mode in ("scan", "restore"):
                require(uploaded > restored, "missing prompt traffic")
        intervals = []
        counts = [n for _, n in members]
        for i in range(1, max(counts)):
            step = fields("step", "active", "ms")
            require(int(step["step"]) == i and int(step["active"]) == sum(i < n for n in counts), step)
            intervals.append(float(step["ms"]))
        result = fields("width", "useful", "seconds", "rate", "groups", "distinct", "uploaded")
        useful = sum(counts) - len(counts)
        elapsed = float(result["seconds"])
        groups = 48 * (min(counts) - 1) if len(counts) == 2 and mode != "serial" else 0
        require(int(result["width"]) == len(counts) and int(result["useful"]) == useful, result)
        require(int(result["groups"]) == groups and 8*groups <= int(result["distinct"]) <= 16*groups, result)
        require(elapsed > 0 and isclose(sum(intervals), elapsed*1000, abs_tol=.001), result)
        require(isclose(useful/elapsed, float(result["rate"]), abs_tol=.002), result)
        first_eight = sum(intervals[:8])
        intervals.sort()
        tails = [intervals[ceil(len(intervals)*q)-1] for q in (.5, .95, .99)]
        print(label, "aggregate tok/s", result["rate"], "step ms p50/p95/p99",
              *(round(v, 2) for v in tails), "expert GiB", round(int(result["uploaded"])/2**30, 2))
        if study:
            print("  prompt GiB", round(uploaded/2**30, 2),
                  "prompt + decode seconds", round(prefill + elapsed, 3))
        if groups:
            costs = fields("attention", "select", "stage", "finish", "conv", "head")
            require(sum(map(float, costs.values())) <= elapsed + .00001, costs)
            print("  paired ms/tick", {k: round(float(v)*48000/groups, 2) for k, v in costs.items()})
        for i in range(2):
            gpu = fields("gpu", "used", "budget")
            require(int(gpu["gpu"]) == i and 0 < int(gpu["used"]) <= int(gpu["budget"]), gpu)

        if (interference or mode in ("scan", "restore")) and groups:
            # Admission is serial. The incoming request starts at the second
            # prompt, so its early response includes any restoration delay.
            incoming_ms = float(prompt["seconds"]) * 1000
            return dict(prompt_s=prefill, total_s=prefill + elapsed, rate=useful/elapsed,
                        incoming_first8_ms=incoming_ms + first_eight,
                        incoming_total_ms=incoming_ms + 1000*elapsed,
                        first8_ms=first_eight, p95_ms=tails[1], p99_ms=tails[2], prompt_GiB=uploaded/2**30,
                        decode_GiB=int(result["uploaded"])/2**30)

    def mixed_gaps():
        for label in ("AB", "BA"):
            gaps = []
            for i in range(1, 48):
                item = fields("yield", "interval_ms")
                require(int(item["yield"]) == i, item)
                require(float(item["interval_ms"]) > 0, item)
                gaps.append(float(item["interval_ms"]))
            total = float(fields("mixed_prompt_ms")["mixed_prompt_ms"])
            resume = float(fields("resume_ms")["resume_ms"])
            require(resume > 0 and sum(gaps) <= total + .025 and total <= sum(gaps) + resume + .025, total)
            gaps.append(resume)
            gaps.sort()
            print(label, "prompt ms", total, "gap ms p50/p95/max", gaps[23], gaps[45], gaps[-1])

    require(next(lines) == "prepared", "worker initialization")
    if dynamic:
        for i in range(3):
            panel(f"isolated {i}", [(8192, 512)])
        arms = []
        candidate = int(mode[-1]) if queue else 1
        for position in range(3):
            name = "aging" if position == candidate else "control"
            require(next(lines) == name, name)
            arm = []
            for first in (0, 1):
                require(next(lines) == f"first={first}", first)
                rows = [(8192, 512), (8192, 512 if first else 177), (8192, 256)]
                if queue:
                    budgets = [512, 130, 131, 41, 384, 256]
                    budgets[1 + first] = 512
                    rows = [(8192, n) for n in budgets]
                result = check_turnover(fields, rows, first, dynamic=True, aging=name == "aging")
                print(name, first, {k: round(v, 3) for k, v in result.items()})
                arm.append(result)
            arms.append(arm)
        end = "queue passed" if queue else "dynamic passed"
        require(next(lines) == end and next(lines, None) is None, "completion")
        arms.insert(1, arms.pop(candidate))
        return arms
    if interference or mode in ("generation", "wide", "routes", "wide-routes"):
        row = (21800 if mode.startswith("wide") else 8192, 512)
        for label in ("A", "B"):
            panel(label, [row])
        if mode.endswith("routes"):
            require(next(lines) == "routes passed" and next(lines, None) is None, "completion")
            return
        arms = []
        candidate = "aging" if aging else "combined"
        for name in (("control", candidate, "control") if interference else ("",)):
            if interference:
                require(next(lines) == name, name)
            arms.append([panel((name + " " + label).strip(), [row, row]) for label in ("AB", "BA")])
        if interference:
            for label, (before, trial, after) in zip(("AB", "BA"), zip(*arms)):
                metrics = ("prompt_GiB", "decode_GiB", "rate", "p99_ms", "total_s")
                require(all(arm[k] > 0 for arm in (before, trial, after) for k in metrics), label)
                print(label, candidate, "vs mean controls %",
                      {k: round(200*trial[k]/(before[k]+after[k])-100, 2) for k in metrics})
        event = fields("refill", "survivor_pause_ms")
        require(int(event["refill"]) == row[0] and float(event["survivor_pause_ms"]) > 0, event)
        if interference:
            print("blocking refill ms", event["survivor_pause_ms"])
            mixed_gaps()
        end = "interference passed" if interference else "generation passed"
        require(next(lines) == end and next(lines, None) is None, "completion")
        return arms
    if mode == "packed":
        lengths = [4096, 4096, 2048, 3584, 3584, 2048]
        for i, size in enumerate(lengths):
            panel(f"isolated {i}", [(size, 17 if i % 2 else 13)])
        arms = [[], [], []]
        for i, size in enumerate(lengths):
            require(int(fields("left")["left"]) == i, "prompt order")
            for arm in range(3):
                result = fields("packed", "first_ms", "both_ms", "bytes")
                is_packed = arm == 1
                require(int(result["packed"]) == is_packed, result)
                first, both = (float(result[k]) for k in ("first_ms", "both_ms"))
                require(0 < first <= both and (is_packed or both > first), result)
                require(int(result["bytes"]) > 0 and int(fields("checked")["checked"]) == 30, result)
                arms[arm].append(dict(first_ms=first, both_ms=both, mean_ms=(first+both)/2,
                                      prefill=(size+lengths[i ^ 1])*1000/both,
                                      GiB=int(result["bytes"])/2**30))
        require(next(lines) == "packed passed" and next(lines, None) is None, "completion")
        scan_summary(arms, mode)
        return
    if mode == "flow":
        for i, row in enumerate(((47, 12), (8192, 60), (8192, 12))):
            panel(f"isolated {i}", [row])
        for slot in (0, 1):
            for early in (0, 1, 0):
                check_flow(fields, slot, early)
        require(next(lines) == "flow passed" and next(lines, None) is None, "completion")
        return
    if mode == "turnover":
        fixtures = [(8192, 173), (31, 9), (1023, 97), (1025, 65), (47, 21), (8192, 512)]
        for i, row in enumerate(fixtures):
            panel(f"isolated {i}", [row])
        for first in (0, 1):
            require(next(lines) == f"first={first}", "slot order")
            check_turnover(fields, fixtures + fixtures[:2], first)
        require(next(lines) == "turnover passed" and next(lines, None) is None, "completion")
        return
    if mode in ("scan", "restore"):
        row = (8192, 129)
        arms = [[], [], []]
        for k in range(3):
            require(next(lines) == f"fixture={k}", "unexpected fixture")
            for label in ("A", "B"):
                panel(f"{k} {label}", [row])
            control = "scan" if mode == "restore" else "combined"
            for arm, name in zip(arms, (control, mode, control)):
                require(next(lines) == name, name)
                for label in ("AB", "BA"):
                    arm.append(panel(f"{k} {name} {label}", [row, row], name == "restore"))
        require(next(lines, None) is None, "unexpected trailing data")
        scan_summary(arms, mode)
        return
    if mode != "pair":
        row = (8192, 129)
        for label in ("A", "B"):
            panel(label, [row])
        if mode == "capture":
            for label in ("AB", "BA"):
                panel(label, [row, row])
        elif study:
            for index, name in enumerate(("control", "combined", "control")):
                if index:
                    require(next(lines) == name, name)
                for label in ("AB", "BA"):
                    panel(name + " " + label, [row, row])
        else:
            mixed_gaps()
        require(next(lines, None) is None, "unexpected trailing data")
        return
    for a, b in [((31, 5), (47, 7)), ((1023, 10), (1025, 8)), ((8192, 129), (8192, 129))]:
        for label, inputs in [("A", [a]), ("B", [b]), ("AB", [a, b]), ("BA", [b, a])]:
            panel(str(a[0]) + " " + label, inputs)
        refill = fields("refill", "survivor_pause_ms")
        require(int(refill["refill"]) == a[0], refill)
        print("refill pause ms", refill["survivor_pause_ms"])
    require(next(lines) == "local-gate control", "missing trailing control")
    panel("control AB", [a, b])
    panel("control BA", [b, a])
    require(next(lines, None) is None, "unexpected trailing data")


if __name__ == "__main__":
    summarize(*sys.argv[1:])
