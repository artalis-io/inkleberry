# SPDX-License-Identifier: Apache-2.0
"""Reconcile one complete Small gateway endurance directory after clean exit."""

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from http_gateway import CHAT
from http_refill import COUNTERS, check
from http_resources import growth


def distribution(values):
    values = sorted(values)
    return {
        "count": len(values),
        "median": statistics.median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "maximum": values[-1],
    }


def reconcile(folder):
    def records(name):
        with (folder / name).open() as lines:
            return [json.loads(line) for line in lines if line.startswith("{")]

    data = records("http.log")
    cycles = [r for r in data if "cycle" in r]
    check(cycles and cycles[-1]["elapsed_s"] >= 28800, "short run")
    check(any("gateway_monitor" in r for r in data), "monitor missing")
    m, v = (len(cycles) + 1) // 2, len(cycles) // 2
    for i, r in enumerate(cycles):
        check(
            (r["cycle"], r["mode"]) == (i + 1, ("--mixed", "--varied")[i % 2]),
            "cycle order",
        )
    for group in (cycles[::2], cycles[1::2]):
        growth([r["idle"] for r in group], endurance=True)
    check(len({r["idle"]["pid"] for r in cycles}) == 1, "worker changed")
    # Two direct requests prove overlap before gateway admission is enabled.
    jobs = 2 + 34 * m + 40 * v
    cancellations = 4 * m + 9 * v
    expected = [jobs, jobs, cancellations, 4 * v, 22 * m + 13 * v]
    last = cycles[-1]["counters"]
    # Preflight probes can themselves trigger refill.
    first = next(r["result"]["metrics"] for r in data if "run" in r)
    expected[3] += first[COUNTERS[3]]
    expected[4] += first[COUNTERS[4]]
    check(
        [r["monitor_cycle"] for r in data if "monitor_cycle" in r]
        == list(range(1, len(cycles) + 1)),
        "incomplete monitor",
    )
    check([last[k] for k in COUNTERS] == expected, "cumulative counters")
    pending = set()
    seen = set()
    outcomes = Counter()
    for r in records("http.err"):
        ident = r["request_id"]
        if r["event"] == "admitted":
            check(ident not in seen, "duplicate admission")
            seen.add(ident)
            pending.add(ident)
        else:
            check(r["event"] == "finished" and ident in pending, "unmatched event")
            pending.remove(ident)
            check(r["cleanup_complete"] and not r["close_status"], "cleanup")
            outcomes[r["outcome"]] += 1
    check(not pending and len(seen) == jobs, "retirement count")
    check(
        outcomes
        == Counter(
            completed=23 * m + 5 * v,
            output_limit=2 + 7 * m + 25 * v,
            cancelled=cancellations,
            rejected=v,
        ),
        outcomes,
    )
    audit = records("gateway.log")
    check(not any(r["event"] == "monitor_failed" for r in audit), "monitor failed")
    statuses = Counter(r["status"] for r in audit if r.get("path") == CHAT)
    check(
        statuses
        == Counter(
            {
                200: 30 * (m + v),
                499: cancellations,
                429: 4 * m,
                401: m + v + 1,
                403: 1,
                400: 1 + v,
            }
        ),
        statuses,
    )
    timed = [r for r in data if "event_ms" in r]
    check(len(timed) == 3 * m + 8 * v, "incomplete cancellation sampling")
    return {
        "cycles": len(cycles),
        "seconds": cycles[-1]["elapsed_s"],
        "backend": outcomes,
        "gateway": statuses,
        "retirement_ms": distribution(r["event_ms"] for r in timed),
        "peer_gap_ms": distribution(
            r["peer_gap_ms"] for r in data if "peer_gap_ms" in r
        ),
    }


if __name__ == "__main__":
    print(json.dumps(reconcile(Path(sys.argv[1])), indent=2))
