#!/usr/bin/env python3
"""Replay Small prompt IDs using Maya ef17e5a's --serve-ik2 stdin protocol."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from inkling2_small_reference import VOCAB


def requests(report, rounds):
    """Reuse only prompt IDs, never another engine's generated history."""
    prompts = report["prompts"]
    n = report["generate"]
    if (type(n) is not int or n < 1 or rounds < 1 or not prompts
            or any(not p or any(type(t) is not int or not 0 <= t < VOCAB for t in p)
                   for p in prompts)):
        raise ValueError("Invalid Small prompt or generation budget")
    previous = None
    for _ in range(rounds):
        for prompt in prompts:
            if previous == prompt[0]:
                raise ValueError("Adjacent requests may reuse a prefix")
            previous = prompt[0]
            yield f"GEN {n} 0 1 0 - " + ",".join(map(str, prompt))


def matched_replay(report, rounds, lines, devices, executable, stdin):
    """Check core-1 ef17e5a build and merged stdout/stderr before accepting rates."""
    builds = {
        0: "d14d1c1df297e4e484e1054c956a5e57df9a99f5249aeb70087aa3b0e0fec8b7",
        2: "bcfbade1a59849953e4125f68bb0c9e17e1a6d9c9446fd7fe4517ab2ef3b80fd",
    }
    if devices not in builds or hashlib.sha256(executable).hexdigest() != builds[devices]:
        raise ValueError("Unexpected Maya executable for this replay")
    expected = "".join(command + "\n" for command in requests(report, rounds)) + "QUIT\n"
    if stdin != expected.encode():
        raise ValueError("Maya stdin differs from the requested token panel")
    return summarize(report, rounds, pinned_startup(lines), devices)


def pinned_startup(lines):
    """The success banner is unconditional even when some registrations fail."""
    lines = iter(lines)
    startup = []
    for line in lines:
        if "cudaHostRegister failed" in line or line.startswith("warm:"):
            raise ValueError("Pageable or prewarmed Maya replay")
        if line.startswith("@"):
            if line.split() != ["@READY", "ctx", "32768"]:
                raise ValueError("Unexpected Maya context or protocol")
            break
        startup.append(line)
    else:
        raise ValueError("Missing Maya startup")
    required = (
        r"expert parallel over 2 GPUs ",
        r"kv cache: FP16 .* across 48 layers\)",
        r"experts in pinned \(mmap\+register\) memory: [1-9]\d*\.\d GiB;",
        r"expert cache, GPU 0: [1-9]\d* slots ",
        r"expert cache, GPU 1: [1-9]\d* slots ",
    )
    for pattern in required:
        if sum(bool(re.match(pattern, row)) for row in startup) != 1:
            raise ValueError("Missing or repeated Maya startup field " + pattern)
    yield line
    yield from lines


def summarize(report, rounds, lines, devices):
    commands = iter(list(requests(report, rounds)))
    ready = False
    tokens, results, counters = [], [], []
    for line in lines:
        if not line.startswith("@"):
            continue
        tag, *args = line.split()
        if tag == "@READY":
            if ready or len(args) != 2 or args[0] != "ctx":
                raise ValueError("Unexpected Maya startup")
            ctx = int(args[1])
            ready = True
        elif not ready:
            raise ValueError("Missing Maya startup")
        elif tag == "@TOK":
            token, = map(int, args)
            if not 0 <= token < VOCAB:
                raise ValueError("Invalid result token")
            tokens.append(token)
        elif tag == "@BYTES":
            phase, gpu, uploaded, hits, misses = args
            if len(counters) >= 3 * devices:
                raise ValueError("Unexpected expert counters")
            step, expected = divmod(len(counters), devices)
            if phase != ("start", "prompt", "decode")[step] or int(gpu) != expected:
                raise ValueError("Missing or out-of-order expert counters")
            values = list(map(int, (uploaded, hits, misses)))
            if min(values) < 0:
                raise ValueError("Negative counter")
            counters.append(values)
        elif tag == "@END":
            reason, length, cached, pre, dec = args
            command = next(commands, None)
            n = len(report["prompts"][len(results) % len(report["prompts"])])
            seconds, decode = float(pre), float(dec)
            if (command is None or reason != "length" or int(length) != n or int(cached)
                    or len(tokens) != report["generate"] or n + len(tokens) > ctx
                    or not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(decode)
                    or decode < 0 or (len(tokens) > 1 and not decode)):
                raise ValueError("Incomplete, cached or mistimed Maya request")
            row = dict(input_tokens=n, request_sha256=hashlib.sha256(command.encode()).hexdigest(),
                       tokens=tokens, prefill_s=seconds, decode_s=decode, prefill_tps=n/seconds,
                       decode_tps=(len(tokens)-1)/decode if len(tokens) > 1 else None)
            if devices:
                if len(counters) != 3 * devices:
                    raise ValueError("Incomplete counters")
                for phase, start in (("prefill", 0), ("decode", devices)):
                    delta = [[b-a for a, b in zip(counters[i], counters[i+devices], strict=True)]
                             for i in range(start, start+devices)]
                    if any(min(values) < 0 for values in delta):
                        raise ValueError("Counters decreased")
                    row[phase + "_per_gpu"] = [dict(upload_bytes=b, hits=h, misses=m) for b, h, m in delta]
            results.append(row)
            counters, tokens = [], []
        else:
            raise ValueError("Unexpected Maya response")
    if tokens or counters or not results or next(commands, None) is not None:
        raise ValueError("Truncated Maya panel")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Inkleberry generation.json")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--log", type=Path, help="Parse the replay instead of writing requests")
    parser.add_argument("--counter-devices", type=int, choices=(1, 2), default=0,
                        help="Require per-device snapshots from the instrumented build")
    parser.add_argument("--matched", nargs=2, type=Path, metavar=("EXECUTABLE", "STDIN"),
                        help="Require core-1 build, exact input and pinned two-GPU EP in combined log")
    args = parser.parse_args()
    if args.matched and not args.log:
        parser.error("--matched requires --log")
    data = json.loads(args.report.read_text())
    if args.log:
        with args.log.open() as stream:
            replay = (data, args.rounds, stream, args.counter_devices)
            if args.matched:
                results = matched_replay(*replay, *(path.read_bytes() for path in args.matched))
            else:
                results = summarize(*replay)
            print(json.dumps(results, allow_nan=False))
    else:
        for request in requests(data, args.rounds):
            print(request)
        print("QUIT")
