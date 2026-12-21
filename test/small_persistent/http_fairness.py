# SPDX-License-Identifier: Apache-2.0
"""Compare three completed direct Small --fairness runs on the same host."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

from http_reconcile import distribution
from http_refill import COUNTERS, check
from http_resources import growth


def panel(rows):
    for row in rows:
        for key in (
            "elapsed_s",
            "peer_gap_ms",
            "peer_first_ms",
            "event_ms",
            "cancel_ms",
            "useful_tps",
        ):
            if key in row:
                check(math.isfinite(row[key]) and row[key] > 0, key)
    elapsed = sum(r["elapsed_s"] for r in rows)
    # Cancelled partial completions do not count as useful work.
    tokens = sum(
        r["tokens"] if "slot" in r else round(r["useful_tps"] * r["elapsed_s"])
        for r in rows
    )
    check(tokens > 0 and math.isfinite(elapsed) and elapsed > 0, "invalid throughput")
    result = {
        "tokens": tokens,
        "seconds": round(elapsed, 3),
        "useful_tps": round(tokens / elapsed, 3),
        "peer_gap_ms": distribution(r["peer_gap_ms"] for r in rows),
        "gaps_at_least_250_ms": sum(r["peer_gap_ms"] >= 250 for r in rows),
        "first_gap_worst": sum(r["gap_index"] == 0 for r in rows),
    }
    for key in ("peer_first_ms", "event_ms", "cancel_ms"):
        if key in rows[0]:
            result[key] = distribution(r[key] for r in rows)
    return result


def summarize(folder, name):
    def records(ext):
        with (folder / f"{name}.{ext}").open() as lines:
            return [json.loads(s) for s in lines if s.startswith("{")]

    data = records("log")
    balanced = [r for r in data if "slot" in r]
    varied = [r for r in data if "stage" in r]
    cases = ["prose", "hungarian", "code", "json"] * 3
    for rows, key, order in (
        (balanced, "slot", (0, 1, 1, 0)),
        (varied, "stage", ("prefill", "decode")),
    ):
        check(
            [(r["case"], r[key]) for r in rows]
            == [(c, k) for c in cases for k in order],
            "incomplete schedule",
        )
    samples = [r["idle"] for r in data if "idle" in r]
    check(
        len(samples) == 51
        and growth(samples, endurance=True) == data[-1]["idle_growth"],
        "memory evidence",
    )
    cycles = [r for r in data if "counters" in r]
    check(
        [(r["cycle"], r["mode"]) for r in cycles]
        == [(i, m) for i in range(3) for m in ("--balanced", "--varied")],
        "missing cycles",
    )
    totals = [cycles[-1]["counters"][k] for k in COUNTERS]
    check(totals == [306, 306, 30, 36, 66], totals)
    seen, pending, outcomes = set(), set(), Counter()
    for r in records("err"):
        ident = r["request_id"]
        if r["event"] in ("admitted", "rejected"):
            check(ident not in seen, "duplicate request")
            seen.add(ident)
            if r["event"] == "rejected":
                check(
                    r["http_status"] == 401
                    and r["error_code"] == "unauthorized"
                    and not r["native_called"],
                    "unexpected early rejection",
                )
                continue
            pending.add(ident)
        else:
            check(
                r["event"] == "finished"
                and r["cleanup_complete"]
                and not r["close_status"],
                "unclean retirement",
            )
            pending.remove(ident)
            outcomes[r["outcome"]] += 1
    check(
        not pending
        and len(seen) == 312
        and outcomes["cancelled"] == 30
        and outcomes["rejected"] == 3
        and outcomes["output_limit"] + outcomes["completed"] == 273,
        outcomes,
    )
    return {
        "reference_sha256": data[-1]["reference_sha256"],
        "outcomes": outcomes,
        "idle_growth": data[-1]["idle_growth"],
        "idle_range": {
            k: [min(s[k] for s in samples), max(s[k] for s in samples)]
            for k in samples[0]
            if k not in ("time_ns", "pid")
        },
        "balanced": panel(balanced),
        "varied": panel(varied),
        # Logged slot is the vacancy. The survivor is in the opposite lane.
        "survivor": [
            panel([r for r in balanced if r["slot"] != slot]) for slot in (0, 1)
        ],
        "cancel": {
            stage: panel([r for r in varied if r["stage"] == stage])
            for stage in ("prefill", "decode")
        },
    }


def compare(folder):
    check((folder / "exit.code").read_text().strip() == "0", "incomplete run")
    profiles = {name: summarize(folder, name) for name in ("s2", "one", "start")}
    check(
        len({r["reference_sha256"] for r in profiles.values()}) == 1,
        "reference mismatch",
    )
    shared = []
    for name, profile in profiles.items():
        lines = (folder / f"{name}.sha256").read_text().splitlines()
        inputs = {
            Path(path).name: digest for digest, path in (line.split() for line in lines)
        }
        check(
            len(inputs) == len(lines)
            and {
                "gateway-host",
                "frame.so",
                "stage.so",
                "persistent.so",
                "http_refill.py",
                "http_varied.py",
                "http_resources.py",
            }
            <= inputs.keys(),
            "missing or duplicated inputs",
        )
        profile["provider_sha256"] = inputs.pop("libinkleberry-small.so")
        shared.append(inputs)
    check(shared[0] == shared[1] == shared[2], "unmatched inputs")
    check(
        len({r["provider_sha256"] for r in profiles.values()}) == 3,
        "duplicate provider",
    )
    return profiles


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
