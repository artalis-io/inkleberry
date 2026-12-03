#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Validate complete B=2 feasibility receipts and summarize paired measurements.

Usage: python3 tools/qualify_batch2.py run.jsonl run-report.json > summary.json
Serial controls are private-lane eager runs, NOT production graph/spec throughput.
"""
import json
import math
from pathlib import Path
import statistics
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def variant(record):
    return record.get("variant", record["grouped_head"])


def distribution(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def analyze(records, run_report):
    require(isinstance(run_report, dict) and type(run_report.get("exit_code")) is int and run_report["exit_code"] == 0,
            "missing/failed process completion (including singleton replay and cleanup)")
    panels = []
    panel = None
    group_levels = set()
    for record in records:
        require(isinstance(record, dict), "invalid record")
        kind = record.get("kind")
        if kind == "workload":
            require(record.get("pair") == len(panels), "missing/reordered workload")
            require(record.get("cases") == [[0, 2], [3, 5], [4, 6]][len(panels)], "wrong workload cases")
            require(len(record.get("prompt_tokens", [])) == 2 and
                    all(positive(n) and n <= 32768 - 96 for n in record["prompt_tokens"]), "invalid prompt sizes")
            panel = {"workload": record, "pairs": [], "logits": [], "head": []}
            panels.append(panel)
        else:
            require(panel is not None, "result before workload")
            if kind == "pair":
                require(record.get("pass") is True, "failed pair")
                require(all(positive(record.get(k)) for k in
                            ["decode_tokens", "decode_ns", "wall_ns", "handoff_ns", "history_bytes_per_lane"]),
                        "invalid timing/count")
                require(record["wall_ns"] >= record["decode_ns"] + record["handoff_ns"], "invalid phase accounting")
                require(len(record.get("counts", [])) == 2 and all(positive(x) and x <= 96 for x in record["counts"]),
                        "invalid lane counts")
                require(sum(record["counts"]) == record["decode_tokens"] + 2, "token accounting mismatch")
                if "group_level" in record:
                    level = record["group_level"]
                    require(type(level) is int and 0 <= level <= 7, "invalid group level")
                    require(variant(record) == 1 or level == 0, "grouped control")
                    if variant(record) == 1:
                        group_levels.add(level)
                panel["pairs"].append(record)
            elif kind == "head_logits":
                require(record.get("pass") is True and record.get("argmax_equal") is True, "failed head logits")
                require(type(record.get("max_abs")) in (int, float) and
                        math.isfinite(record["max_abs"]) and record["max_abs"] >= 0 and
                        type(record.get("differing")) is int and 0 <= record["differing"] <= 400116,
                        "invalid logit diagnostics")
                panel["logits"].append(record)
            elif kind == "head_timing":
                require(all(type(record.get(k)) in (int, float) and 0 < record[k] < float("inf")
                            for k in ["control_before_ms", "candidate_ms", "control_after_ms"]),
                        "invalid head timing")
                panel["head"].append(record)
            else:
                raise ValueError("unexpected record kind")
    require(len(panels) == 3, "incomplete workload panel")
    summaries = []
    for panel in panels:
        pairs = panel["pairs"]
        require(len(pairs) == 35, "incomplete control/candidate blocks or mask probes")
        gains, rates, wall_gains = [], [], []
        for rep in range(11):
            block = pairs[rep * 3:rep * 3 + 3]
            require([variant(r) for r in block] == [0, 1, 0], "invalid control order")
            require(all(r["repetition"] == rep and r["reverse"] == rep % 2 and r["cancel_lane"] == -1
                        for r in block), "invalid repetition or lane order")
            require(all(r["counts"] == block[0]["counts"] for r in block), "unmatched workload")
            if rep:
                a, b, c = block
                gains.append(min(a["decode_ns"], c["decode_ns"]) / b["decode_ns"] - 1)
                wall_gains.append(min(a["wall_ns"], c["wall_ns"]) / b["wall_ns"] - 1)
                rates.append(b["decode_tokens"] * 1e9 / b["decode_ns"])
        require([(variant(r), r["cancel_lane"], r["reverse"], r["repetition"])
                 for r in pairs[-2:]] == [(1, 0, 0, 11), (1, 1, 1, 11)], "missing lane-mask probes")
        for r in pairs[-2:]:
            expected = list(pairs[0]["counts"])
            expected[r["cancel_lane"]] = min(4, expected[r["cancel_lane"]])
            require(r["counts"] == expected, "mask damaged peer or wrong retirement count")
        require(len(panel["logits"]) == 2, "missing full-logit probes")
        require(len(panel["head"]) == 22, "incomplete head repetitions")
        require([r["repetition"] for r in panel["head"]] == list(range(11)) * 2,
                "invalid head repetition order")
        head_gains = [min(r["control_before_ms"], r["control_after_ms"]) / r["candidate_ms"] - 1
                      for r in panel["head"] if r["repetition"]]
        summaries.append({"workload": panel["workload"], "measured_blocks": 10,
                          "paired_decode_gain": distribution(gains),
                          "paired_wall_gain": distribution(wall_gains),
                          "candidate_aggregate_decode_tokens_s": distribution(rates),
                          "head_gain": distribution(head_gains), "head_logits": panel["logits"],
                          "history_bytes_per_lane": pairs[0]["history_bytes_per_lane"]})
    require(len(group_levels) <= 1, "mixed candidate group levels")
    level = next(iter(group_levels), None)
    modes = {0: "row-contiguous reference", 1: "QKV projections", 2: "dense projections",
             3: "dense projections and controllers", 4: "controller launch coalescing",
             5: "output projection", 6: "output projection and controllers",
             7: "singleton-arithmetic dense projections and controllers"}
    scope = modes[level] if level is not None else "private histories and grouped LM head"
    return {"format_version": 1, "passed": True, "candidate_group_level": level,
            "scope": "B2 " + scope + "; not a serving or release qualification",
            "panels": summaries}


def analyze_mma_profile(records, run_report, *, tasks=False, queue_width=None, long_width=None):
    """Fixed-width profile-local isolation evidence, never a promotion receipt."""
    require(isinstance(run_report, dict) and type(run_report.get('exit_code')) is int and
            run_report['exit_code'] == 0, 'failed/incomplete MMA process or legacy replay')
    panels, current, pending = [], None, None
    require(sum(bool(x) for x in (tasks, queue_width, long_width)) <= 1, 'separate task and queue campaigns')
    width = long_width or queue_width or 2
    require(not long_width or long_width in (2,4), 'unsupported long-output width')
    require(width in (2,4,8), 'unsupported cohort width')
    queue = [0,1,2,3,4,5,6,0]
    cases = ([list(range(i,i+width)) for i in range(0,4,width)] if long_width else
             [queue[i:i+width] for i in range(0,8,width)] if queue_width else
             [[0,1],[2,3],[4,5],[6,0]] if tasks else [[0,2],[3,5],[4,6]])
    profile = 'grouped-mma-v1-experimental' if width == 2 else f'grouped-mma-width{width}-v1-experimental'
    repeats = 3 if tasks or long_width else 11
    limit = 8192 if long_width else 2048 if tasks else 96
    for record in records:
        require(isinstance(record, dict), 'invalid MMA record')
        kind = record.get('kind')
        if kind == 'workload':
            require(pending is None and len(panels) < len(cases), 'incomplete/redundant workload')
            require(record.get('pair') == len(panels) and
                    record.get('cases') == cases[len(panels)], 'wrong workload')
            require(not (queue_width or long_width) or record.get('physical_width')==width, 'wrong physical width')
            current = []; panels.append(current)
        elif kind == 'pair':
            require(current is not None and pending is None and record.get('pass') is True and
                    record.get('group_level') == 3 and record.get('variant') == 1 and
                    record.get('grouped_head') == 1, 'profile dispatch/pair failure')
            pending = record
        elif kind == 'profile_trial':
            require(pending is not None and record.get('pass') is True and
                    record.get('profile') == profile and
                    record.get('physical_width') == width and record.get('group_level') == 3,
                    'missing/mismatched numerical profile')
            for field in ['reverse', 'cancel_lane', 'repetition']:
                require(record.get(field) == pending.get(field), 'trial/pair mismatch')
            tokens = record.get('tokens')
            require(isinstance(tokens, list) and len(tokens) == width and
                    all(isinstance(row, list) and 1 <= len(row) <= limit and
                        all(type(t) is int and 0 <= t < 200058 for t in row) for row in tokens) and
                    [len(row) for row in tokens] == pending.get('counts'), 'bad profile tokens')
            current.append(record); pending = None
        elif kind == 'task_timing' and (tasks or queue_width or long_width):
            require(current and pending is None and '_times' not in current[-1], 'unpaired task timing')
            previous = current[-1]
            require(record.get('solo_lane') == previous['solo_lane'] and
                    record.get('repetition') == previous['repetition'], 'wrong timing owner')
            times = record.get('times')
            require(isinstance(times,list) and len(times)==width and all(isinstance(t,list) and
                    len(t)==len(tokens) and all(type(x)is int and x>0 for x in t) and
                    all(a<b for a,b in zip(t,t[1:])) for t,tokens in zip(times,previous['tokens'])),
                    'invalid per-request token timeline')
            previous['_times'] = times
        else:
            raise ValueError('unexpected MMA record kind')
    require(len(panels) == len(cases) and pending is None, 'incomplete MMA campaign')
    for trials in panels:
        require(len(trials) == repeats+3*width, 'incomplete occupancy/permutation/mask campaign')
        require(not (tasks or queue_width or long_width) or all('_times' in r for r in trials), 'missing task timelines')
        for lane in range(width):
            r = trials[lane]
            require(r.get('capture') is True and r.get('solo_lane') == lane and
                    r['reverse'] == 0 and r['cancel_lane'] == -1 and r['repetition'] == 0 and
                    all(len(t)==1 for i,t in enumerate(r['tokens']) if i!=lane), 'not an independent padded-solo baseline')
        baseline = [trials[i]['tokens'][i] for i in range(width)]
        require(not long_width or all(len(t) >= 2048 and t[-1] == 200006 for t in baseline),
                'long-output baseline is short or did not reach EOS')
        for index, r in enumerate(trials[width:]):
            require(r.get('capture') is False, 'unexpected baseline recapture')
            if index < repeats:
                solo, cancel, reverse, rep = -1, -1, index % 2, index
            elif index < repeats+width:
                solo, cancel, reverse, rep = -1, index-repeats, index-repeats, 11
            else:
                solo, cancel, reverse, rep = index-repeats-width, -1, 1, 12
            require((r.get('solo_lane'), r['cancel_lane'], r['reverse'], r['repetition']) ==
                    (solo, cancel, reverse, rep), 'wrong isolation schedule')
            for lane in range(width):
                limit = 1 if solo >= 0 and solo != lane else (1024 if long_width else 4) if cancel == lane else len(baseline[lane])
                require(r['tokens'][lane] == baseline[lane][:limit], 'occupancy changed MMA tokens')
    return {'format_version': 1, 'passed': True, 'profile': profile,
            'scope': f'Fixed-width B{width} profile-local isolation only; NOT numerical/task/performance promotion',
            'pair_trials': len(cases)*(repeats+3*width), 'solo_baselines': width*len(cases), 'legacy_replays': width*len(cases),
            'promotion_ready': False,
            'pending': ['later teacher-forced reference frontiers', 'independent held-out tasks',
                        'matched combined-path >10% throughput', 'wider-width qualification']}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    try:
        records = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
        print(json.dumps(analyze(records, json.loads(Path(sys.argv[2]).read_text())), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"invalid B2 receipt: {exc}") from exc


if __name__ == "__main__":
    main()
