# SPDX-License-Identifier: Apache-2.0
"""Attribute direct SSE stalls to joined Small prefill intervals, on one Linux clock."""

import itertools
import json
import sys
from pathlib import Path

from http_refill import check
from http_varied import cases


def matched_cases(chat, send):
    prompts = {c[0]: c for c in cases(chat)}
    source = Path(__file__).resolve().parents[2] / "src/infer/small"
    document = "\n".join(
        (source / name).read_text() for name in ("batch.h", "provider.c")
    )
    for name in ("code", "json"):
        _, peer, incoming, delay, cut = prompts[name]
        yield prompts[name]
        # Hold the survivor and generation budget constant. Replace padding
        # with actual repository source, matching template-inclusive length.
        target = 5525 if name == "code" else 7415
        lo, hi = 0, len(document)
        while lo <= hi:
            mid = (lo + hi) // 2
            body = chat(
                "Reference material:\n"
                + document[:mid]
                + "\nList the integers 1 through 1000 in order, one per line.",
                incoming["max_tokens"],
            )
            conn = send(
                "/tokenize", {"model": body["model"], "messages": body["messages"]}
            )
            try:
                with conn.getresponse() as response:
                    check(response.status == 200, ("tokenize", response.status))
                    n = json.load(response)["count"]
            finally:
                conn.close()
            if abs(n - target) <= 3:
                yield "repo-" + name, peer, body, delay, cut
                break
            if n < target:
                lo = mid + 1
            else:
                hi = mid - 1
        else:
            raise ValueError("repository input length mismatch")


def analyze(log, trace):
    steps, admissions = [], []
    for line in trace:
        if line.startswith("ifn_yield "):
            _, layer, begin, end = line.split()
            steps.append((int(layer), float(begin), float(end)))
        elif line.startswith("ifn_admit "):
            _, slot, tokens, start, end = line.split()
            if int(tokens) > 5000 and steps:
                admissions.append(
                    (int(slot), int(tokens), float(start), float(end), steps)
                )
            steps = []
    # The common qualification prologue refills a 7K padding prompt.
    check(len(admissions) == 17 and admissions[0][1] >= 7000, "missing smoke refill")
    smoke_end = admissions.pop(0)[3]
    times = None
    rows = []
    for line in log:
        entry = json.loads(line)
        if "fragment_times" in entry:
            check(times is None, "duplicate stream")
            times = entry["fragment_times"]
        if "slot" not in entry:
            continue
        slot, tokens, start, end, steps = admissions.pop(0)
        check(
            slot == entry["slot"]
            and tokens == entry["incoming_tokens"]
            and smoke_end
            <= entry["begin_s"]
            <= start
            < end
            <= entry["begin_s"] + entry["elapsed_s"],
            "trace association",
        )
        check([s[0] for s in steps] == list(range(1, 48)), "missing yield")
        stamps = [start, *(x for _, a, b in steps for x in (a, b)), end]
        check(stamps == sorted(stamps), "inverted worker timestamps")
        check(times and len(times) > 1 and times == sorted(times), "invalid stream")
        i = entry["gap_index"]
        left, right = times[i : i + 2]
        check(
            round((right - left) * 1000, 2) == entry["peer_gap_ms"]
            and right - left == max(b - a for a, b in itertools.pairwise(times)),
            "gap mismatch",
        )
        times = None

        # Partition the actual worst observed interval, including time
        # outside admission. These are elapsed times, not GPU busy times.
        def overlap(a, b, left=left, right=right):
            return 1000 * max(0, min(right, b) - max(left, a))

        borrowed = sum(overlap(a, b) for _, a, b in steps)
        suspended = overlap(start, end)
        where = max(
            [
                (overlap(a, b), k)
                for k, (a, b) in enumerate(
                    zip(
                        [start] + [s[2] for s in steps],
                        [s[1] for s in steps] + [end],
                        strict=True,
                    )
                )
            ]
        )
        # Exclude first and last handoffs. Even a free final handoff leaves
        # these observed intervals between consecutive peer emissions.
        intervals = [(b[2] - a[2]) * 1000 for a, b in itertools.pairwise(steps)]
        rows.append(
            {
                "case": entry["case"],
                "tokens": tokens,
                "survivor": 1 - slot,
                "gap_ms": entry["peer_gap_ms"],
                "internal_max_ms": round(max(intervals), 2),
                "internal_over_target": sum(t >= 250 for t in intervals),
                "layer": where[1] if where[0] else None,
                "prompt_ms": round(suspended - borrowed, 3),
                "borrowed_ms": round(borrowed, 3),
                "outside_ms": round((right - left) * 1000 - suspended, 3),
                "first_ms": entry["peer_first_ms"],
                "elapsed_s": entry["elapsed_s"],
                "useful": entry["tokens"],
            }
        )
    check(len(rows) == 16 and not admissions and times is None, "incomplete traces")
    return rows


if __name__ == "__main__":
    with open(sys.argv[1]) as log, open(sys.argv[2]) as trace:
        print(json.dumps(analyze(log, trace), indent=2))
