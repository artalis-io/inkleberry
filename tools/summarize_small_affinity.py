#!/usr/bin/env python3
"""Qualify reordered lanes against independent controls and account for queue delay."""
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys

from benchmark_small_affinity import order, permute
from benchmark_small_campaign import check_admission
from inkling2_small_reference import PROVENANCE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from inkling2_small_pipeline import qualify


def stats(values):
    data = sorted(values)
    return [data[math.ceil(q*len(data))-1] for q in (.50, .95, .99, 1)]


def measure(runs, indices):
    """Cold cohort excluded. Eight requests are available at each pair's start."""
    timelines = {}
    totals = {}
    for key in ("prefill", "decode", "wall"):
        phases = [r[key] for r in runs[1:]]
        rates = [p["tokens"]/p["seconds"] for p in phases]
        totals[key] = dict(tps=sum(p["tokens"] for p in phases)/sum(p["seconds"] for p in phases),
                           median_min_max=[median(rates), min(rates), max(rates)],
                           pair_s=[phases[i]["seconds"] + phases[i+1]["seconds"] for i in (0, 2, 4)],
                           upload=sum(p["experts"]["upload_bytes"] for p in phases))
    gaps = []
    spans = []
    for c, run in enumerate(runs[1:]):
        wait = runs[c]["wall"]["seconds"] if c % 2 else 0
        ready = run["wall"]["ttft"]
        finishes = []
        for lane, (ttft, intervals) in enumerate(zip(run["wall"]["ttft"], run["intervals"], strict=True)):
            request = indices[4*(c+1)+lane]
            finish = ttft + sum(intervals)
            finishes.append(finish)
            gaps.extend(t * 1000 for t in intervals)
            timelines[request] = dict(wait=wait, ttft=ttft, queued_ttft=wait+ttft,
                                      completion=wait+finish, tps=len(intervals)/sum(intervals))
        spans.append(max(finishes) - min(ready))
    # Count only after-first tokens. The earliest first emission can precede
    # the decode phase by seconds while other lanes finish their prompts.
    totals["emission_tps"] = sum(len(lane) for r in runs[1:] for lane in r["intervals"]) / sum(spans)
    totals["itl_ms"] = stats(gaps)
    for k in ("ttft", "queued_ttft", "completion", "tps"):
        totals[k] = stats([r[k] for r in timelines.values()])
    totals["timelines"] = timelines
    totals["storage"] = sum(r["wall"]["experts"]["process_storage_read_bytes"] for r in runs[1:])
    return totals


def compare(solo, root):
    indices = order(solo["prompts"])
    if (indices != json.loads((root/"order.json").read_text()) or
            any(solo.get(k) != v for k, v in PROVENANCE.items()) or solo["generate"] != 128
            or any(len(r["tokens"]) != 128 for r in solo["runs"])):
        raise ValueError("Invalid reference or unexpected order")
    control = None
    result = {}
    for arm in ("before", "grouped-trial", "after"):
        report = json.loads((root/arm/"pipeline.json").read_text())
        mapping = indices if arm == "grouped-trial" else list(range(28))
        if (report["mode"] != "overlap" or report["paired_decode"] or report.get("joint_prompt")
                or report["profile"] != solo["profile"] or report["prefill_width"] != 128
                or report["turnover_width"] != 4):
            raise ValueError("Expected independent B4")
        qualify(permute(solo, mapping), report)
        runs = report.pop("runs")
        report.pop("prompts")
        check_admission(report, 1)
        if control is None:
            control = report
        if report != control:
            raise ValueError("Configuration drift")
        result[arm] = measure(runs, mapping)
    # Bootstrap the three matched eight-request panels, never disjoint cohorts.
    for phase in ("prefill", "decode", "wall"):
        trial = result["grouped-trial"][phase]["pair_s"]
        for key in ("before", "after"):
            base = result[key][phase]["pair_s"]
            ratios = sorted(sum(base[i] for i in ids)/sum(trial[i] for i in ids)
                            for ids in product(range(3), repeat=3))
            result["grouped-trial"][phase]["vs_" + key] = [ratios[0], sum(base)/sum(trial), ratios[-1]]
    for key in ("before", "after"):
        trial = result["grouped-trial"]["timelines"]
        base = result[key]["timelines"]
        for metric in ("queued_ttft", "completion"):
            deltas = [row[metric] - base[i][metric] for i, row in trial.items()]
            result["grouped-trial"][metric+"_vs_"+key] = dict(
                slower=sum(x > 0 for x in deltas), low=min(deltas), high=max(deltas))
    return result


if __name__ == "__main__":
    print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))))
