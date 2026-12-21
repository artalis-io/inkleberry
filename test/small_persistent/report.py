# SPDX-License-Identifier: Apache-2.0
"""Check one fixed P1 panel after the native client has exited successfully."""
import math
import statistics
import sys
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ValueError(label)


def field(rows, key):
    values = [float(r[key]) for r in rows]
    require(all(math.isfinite(x) and x >= 0 for x in values), key)
    return values


def summary(rows, key):
    vals = sorted(field(rows, key))
    return dict(median=statistics.median(vals), p99=vals[math.ceil(0.99 * len(vals))-1],
                minimum=vals[0], maximum=vals[-1])


groups = []
closed = []
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.startswith(("map=", "prepare=", "uploads=", "close=")):
        continue
    row = dict(kv.split("=", 1) for kv in line.split())
    if "map" in row:
        require(row["status"] == "0", "checkpoint")
        print("model seconds", row["map"])
    elif "prepare" in row:
        require(len(groups) == len(closed), "missing retirement")
        require((int(row["status"]) != 0) == (len(groups) < 3), "fault campaign")
        groups.append([])
    elif "close" in row:
        require(row["status"] == "0", "retirement")
        closed.append(row)
    else:
        require(int(row["request"]) == len(groups[-1]), "sequence")
        for device in range(2):
            require(int(row[f"gpu{device}"]) <= int(row[f"budget{device}"]), "device budget")
        require(int(row["anon"]) <= 8192*1024 and int(row["pinned_bytes"]) <= 16*1024**2, "host budget")
        groups[-1].append(row)
require(len(closed) == 7 and list(map(len, groups)) == [0, 0, 0, 0, 1, 1, 111], "coverage")
runs = groups[-1]
for a, b in [(groups[4][0], runs[0]), (groups[5][0], runs[8]), (runs[0], runs[7]),
             (runs[7], runs[9]), (runs[9], runs[10])]:
    require(a["digest"] == b["digest"], "independent replay")
tail = runs[11:]
for i, row in enumerate(tail):
    require(int(row["out"]) == 4 and int(row["n"]) == 32+i%4, "short run")
    require(row["digest"] == tail[i % 12]["digest"], "short replay")
for row in runs[:11]:
    require(int(row["out"]) == 512 and int(row["n"]) == 8192, "long run")
for key in ["gpu0", "gpu1", "anon", "rss", "pinned_bytes", "reset_us"]:
    print(key, summary(runs, key), "100-request delta", int(tail[-1][key]) - int(tail[0][key]) if key != "reset_us" else "-")
for label, cohort in [("cold", runs[:1]), ("warm", runs[1:7]), ("code", runs[8:9]),
                      ("return", runs[9:10]), ("repeat", runs[10:11]), ("short", tail)]:
    steps = sum(int(r["out"])-1 for r in cohort)
    print(label, "decode", steps/sum(field(cohort, "decode")),
          "TTFT", summary(cohort, "ttft"), "reset_us", summary(cohort, "reset_us"))
print("closed", [(x["gpu0"], x["gpu1"]) for x in closed])
