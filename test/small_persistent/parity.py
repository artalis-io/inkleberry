# SPDX-License-Identifier: Apache-2.0
"""Cross-check first predictions and report rates without mixing context semantics."""
from pathlib import Path
from statistics import median
import json
import math
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(path, length=8192):
    doc = json.loads(Path(path).read_bytes())
    require(doc["revision"] == "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
            and doc["prefill_profile"] == "native-nvfp4x4-f32-v1"
            and len(doc["runs"]) == len(doc["prompts"]) == 7, "seven-prompt reference")
    for ids, run in zip(doc["prompts"], doc["runs"]):
        require(len(ids) == length and len(run["tokens"]) == 1 and
                math.isfinite(run["prefill_seconds"]) and run["prefill_seconds"] > 0 and
                len(bytes.fromhex(run["logits_sha256"])) == 32, "invalid reference row")
    return doc


def report(doc, path, mode):
    wide = mode == "wide"
    trace = mode == "timeline"
    require(wide or trace or mode == "parity", mode)
    text = Path(path).read_text().splitlines()
    rows = iter(line for line in text if line.startswith(("arm=", "fixture=", "parity ", "wide ")))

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
        length = 21800 if wide else 8192
        rotation = [check("rotation", [ref], length) for ref in oracle]
        for name, times in (("driver", [r["prefill_seconds"] for r in doc["runs"]]),
                            ("persistent", [r[0] for r in rotation])):
            print(name, "cold s", times[0], "fresh tok/s", 6*length/sum(times[1:]))
    if wide:
        require(next(rows, None) == "wide passed" and next(rows, None) is None, "completion")
        return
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


def compare(doc, paths, wide=False):
    """Require the same binary, inputs, expert bytes and outputs in all arms."""
    require(len(paths) == 3, "expected direct, pinned and return directories")
    timings = []
    for arm, path in enumerate(map(Path, paths)):
        manifest = [line.split()[0] for line in (path/"inputs.sha256").read_text().splitlines()]
        require(len(manifest) == 3 and all(len(bytes.fromhex(h)) == 32 for h in manifest),
                "binary and inputs")
        result = path/"results"
        report(doc, result, "wide" if wide else "parity")
        lines = result.read_text().splitlines()
        packs = [line.split() for line in lines if line.startswith("packing_s=")]
        rows = [line.split() for line in lines if line.startswith("arm=")]
        require(len(packs) == (len(rows) if arm == 1 else 0), "unexpected staging mode")
        for pack in packs:
            times = pack[0].split("=")[1].split(",")
            require(len(times) == 2 and all(0 < float(t) < math.inf for t in times)
                    and pack[1:] == ["pinned_budget=150994944"], "staging counters")
        identity = manifest, [row[:2] + row[3:] for row in rows]
        if arm == 0:
            baseline = identity
        require(identity == baseline, "changed inputs, uploads or predictions")
        timings.append([float(row[2].split("=")[1]) for row in rows])
    for label, names in (("fresh", {"arm=rotation"}), ("contiguous", {"arm=before", "arm=after"}),
                         ("packed", {"arm=packed"})):
        indices = [i for i, row in enumerate(rows) if i and row[0] in names]
        if wide and label != "fresh":
            continue
        samples = [[arm[i] for i in indices] for arm in timings]
        speeds = [(21800 if wide else 8192)*len(indices)/sum(row) for row in samples]
        deltas = [100*(2*b/(a+c)-1) for a, b, c in zip(*samples)]
        print(label, "tok/s", *(round(v, 2) for v in speeds), "paired latency % median/min/max",
              *(round(f(deltas), 2) for f in (median, min, max)))


if __name__ == "__main__":
    wide = len(sys.argv) > 2 and sys.argv[2] == "--wide"
    if wide:
        sys.argv.pop(2)
    data = load(sys.argv[1], 21800 if wide else 8192)
    if len(sys.argv) == 2:
        for prompt, run in zip(data["prompts"], data["runs"]):
            print(*prompt, *run["tokens"])
    elif sys.argv[2] == "--compare":
        compare(data, sys.argv[3:], wide)
    else:
        report(data, *sys.argv[2:])
