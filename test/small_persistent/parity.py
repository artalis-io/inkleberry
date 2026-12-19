# SPDX-License-Identifier: Apache-2.0
"""Cross-check first predictions and report rates without mixing context semantics."""
from pathlib import Path
import json
import math
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    doc = json.loads(Path(path).read_bytes())
    require(doc["revision"] == "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
            and doc["prefill_profile"] == "native-nvfp4x4-f32-v1"
            and len(doc["runs"]) == len(doc["prompts"]) == 7, "8K reference")
    for ids, run in zip(doc["prompts"], doc["runs"]):
        require(len(ids) == 8192 and len(run["tokens"]) == 1 and
                math.isfinite(run["prefill_seconds"]) and run["prefill_seconds"] > 0 and
                len(bytes.fromhex(run["logits_sha256"])) == 32, "invalid reference row")
    return doc


def report(doc, path, mode):
    trace = mode == "timeline"
    require(trace or mode == "parity", mode)
    text = Path(path).read_text().splitlines()
    rows = iter(line for line in text if line.startswith(("arm=", "fixture=", "parity ")))

    def check(label, refs, length=8192):
        parts = next(rows, "").split()
        keys = ["arm", "rows", "seconds", "gpu0", "gpu1"]
        for i in range(len(refs)):
            keys.extend((f"token{i}", f"hash{i}"))
        require([p.partition("=")[0] for p in parts] == keys, (label, parts))
        fields = dict(p.split("=", 1) for p in parts)
        seconds = float(fields["seconds"])
        sizes = [int(fields[f"gpu{i}"]) for i in range(2)]
        size = sum(sizes)
        require(math.isfinite(seconds) and seconds > 0 and min(sizes) >= 0 and size > 0 and
                fields["arm"] == label and int(fields["rows"]) == length, fields)
        actual = []
        for i, expected in enumerate(refs):
            result = int(fields[f"token{i}"]), fields[f"hash{i}"]
            require(len(bytes.fromhex(result[1])) == 32 and
                    (expected is None or expected == result), (label, expected, result))
            actual.append(result)
        return seconds, size / 2**30, actual[0]

    oracle = [(r["tokens"][0], r["logits_sha256"]) for r in doc["runs"]]
    if not trace:
        rotation = [check("rotation", [ref]) for ref in oracle]
        for name, times in (("driver", [r["prefill_seconds"] for r in doc["runs"]]),
                            ("persistent", [r[0] for r in rotation])):
            print(name, "cold s", times[0], "fresh tok/s", 49152/sum(times[1:]))
    for i in range(1, 2 if trace else 4):
        require(next(rows, None) == f"fixture={i}", "order")
        if trace:
            check("warm", [oracle[i]])
        halves = [check("half", [None], 4096)[2] for _ in range(2)]
        before = check("before", [oracle[i]])
        packed = check("packed", halves)
        if not trace:
            after = check("after", [oracle[i]])
            print(i, "seconds and GiB", before[:2], packed[:2], after[:2])
    require(next(rows, None) == "parity passed" and next(rows, None) is None, "completion")
    print(mode, "first token IDs and logit hashes verified")


if __name__ == "__main__":
    data = load(sys.argv[1])
    if len(sys.argv) == 2:
        for prompt, run in zip(data["prompts"], data["runs"]):
            print(*prompt, *run["tokens"])
    else:
        report(data, *sys.argv[2:])
