# SPDX-License-Identifier: Apache-2.0
"""Summarize a completed native pair run. Token and logit checks run inside C."""
from math import ceil, isclose, isfinite
from pathlib import Path
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(path, mode="pair"):
    require(mode in ("pair", "mixed", "retention", "serial", "capture"), mode)
    study = mode in ("serial", "retention")
    lines = iter(Path(path).read_text().splitlines())

    def fields(*keys):
        row = dict(part.split("=", 1) for part in next(lines).split())
        require(set(row) == set(keys), row)
        require(all(isfinite(float(v)) and float(v) >= 0 for v in row.values()), row)
        return row

    def panel(label, members):
        prefill = 0.0
        for length, _ in members:
            prompt = fields("prompt", "seconds")
            require(int(prompt["prompt"]) == length, prompt)
            prefill += float(prompt["seconds"])
        if study:
            uploaded = int(fields("prompt_uploaded")["prompt_uploaded"])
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

    require(next(lines) == "prepared", "worker initialization")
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
            for label in ("AB", "BA"):
                gaps = []
                for i in range(1, 48):
                    item = fields("yield", "interval_ms")
                    require(int(item["yield"]) == i, item)
                    gaps.append(float(item["interval_ms"]))
                total = float(fields("mixed_prompt_ms")["mixed_prompt_ms"])
                resume = float(fields("resume_ms")["resume_ms"])
                require(sum(gaps) <= total + .025 and total <= sum(gaps) + resume + .025, total)
                gaps.append(resume)
                gaps.sort()
                print(label, "prompt ms", total, "gap ms p50/p95/max", gaps[23], gaps[45], gaps[-1])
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
