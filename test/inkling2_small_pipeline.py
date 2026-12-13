"""Small two-stage qualification. One execution lock per device, one history per request."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import hashlib
from itertools import product
import json
from threading import Lock
from time import monotonic


class Lane:
    """The native frame is already host-visible at the layer cut."""

    def __init__(self, locks, banks, prefill_width=1):
        self.prefill_width = prefill_width
        self.remaining = 0
        self.locks = locks
        self.banks = banks
        self.stage = None
        self.spans = []

    def acquire(self, stage):
        self.locks[stage].acquire()
        self.stage = stage
        self.started = monotonic()
        self.loader.expert_ram = self.banks[stage]

    def release(self):
        stage = self.stage
        self.spans.append((stage, self.started, monotonic()))
        self.stage = None
        self.locks[stage].release()

    def copy(self, source, target, size):
        if self.stage != 0 or self.remaining < 1:
            raise RuntimeError("Unexpected Small pipeline handoff")
        C.memmove(target, source, size)
        # Native stage one hands off one private frame per temporal row.
        # Switch both the device lock and borrowed expert bank exactly once.
        self.remaining -= 1
        if self.remaining:
            return
        self.release()
        self.acquire(1)

    def advance(self, token, predict):
        self.remaining = len(token) if isinstance(token, list) else 1
        if not 1 <= self.remaining <= self.prefill_width:
            raise ValueError("Invalid pipeline chunk width")
        self.acquire(0)
        try:
            result = self.step(token, predict)
            if self.remaining or self.stage != 1:
                raise RuntimeError("Incomplete Small pipeline handoff")
            return result
        finally:
            if self.stage is not None:
                self.release()

    def prefill(self, prompt):
        from inkling2_small_verify import prefill

        prefill(self.advance, prompt, self.prefill_width)
        self.tokens = [self.advance(prompt[-1], True)]
        self.emitted = monotonic()
        return self.emitted

    def decode(self, limit, eos):
        self.intervals = []
        for _ in range(1, limit):
            if self.tokens[-1] in eos:
                break
            self.tokens.append(self.advance(self.tokens[-1], True))
            now = monotonic()
            self.intervals.append(now - self.emitted)
            self.emitted = now


def phase(pool, lanes, work):
    for lane in lanes:
        lane.spans.clear()
    start = monotonic()
    if pool:
        futures = [pool.submit(work, i, lane) for i, lane in enumerate(lanes)]
        results = [f.result() for f in futures]
    else:
        results = [work(i, lane) for i, lane in enumerate(lanes)]
    elapsed = monotonic() - start
    # Stage ownership includes callbacks and transfers. This lower bound
    # on concurrent ownership makes no claim about overlapping GPU kernels.
    busy = sum(end - begin for lane in lanes for _, begin, end in lane.spans)
    return dict(seconds=elapsed, overlap_lower_seconds=max(0, busy - elapsed)), results, start


def run_pair(pool, lanes, prompts, limit, eos, mixed):
    """Time both requests from dispatch to completion, including any barrier."""
    def generate(i, lane):
        ready = lane.prefill(prompts[i])
        if mixed:
            lane.decode(limit, eos)
        return ready

    first, ready, start = phase(pool, lanes, generate)
    run = {}
    if mixed:
        wall = first
    else:
        decode, _, _ = phase(pool, lanes, lambda i, lane: lane.decode(limit, eos))
        wall = dict(seconds=monotonic() - start,
                    overlap_lower_seconds=first["overlap_lower_seconds"] + decode["overlap_lower_seconds"])
        first["tokens"] = sum(map(len, prompts))
        decode["tokens"] = sum(len(lane.intervals) for lane in lanes)
        run.update(prefill=first, decode=decode)
    wall["tokens"] = sum(len(lane.tokens) for lane in lanes)
    wall["ttft"] = [t - start for t in ready]
    if not mixed:
        first["ttft"] = wall["ttft"]
    run.update(wall=wall, tokens=[lane.tokens for lane in lanes],
               intervals=[lane.intervals for lane in lanes])
    return run


def benchmark(args, library, profile, shards, cuda, attention, caches, bind, token_step):
    from inkling2_small_text import CudaAttention, ExpertRAM

    prompts = [args.prompt_ids, args.alternate_prompt_ids]
    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    widths = {"pipeline": args.prefill_width}
    if args.compare_prefill:
        widths = {"before": 1, **widths, "after": 1}
    runs = {name: [] for name in widths}
    with ExitStack() as stack:
        # Distinct LRUs avoid sharing borrowed RAM expert views between stages.
        banks = [ExpertRAM(args.expert_ram_mib << 19) for _ in attention]
        for bank in banks:
            stack.callback(bank.files.close)
        locks = [Lock() for _ in attention]
        lanes = [Lane(locks, banks, args.prefill_width) for _ in prompts]
        other = [CudaAttention(args.cuda_attention, a.gpu, a.first, a.end) for a in attention]
        for lane, states in zip(lanes, (attention, other), strict=True):
            lane.loader = bind(args, shards, None, cuda, states, caches, lane)
            stack.callback(lane.loader.layer_files.close)
        for iteration, name in product(range(args.repeat), widths):
            with ExitStack() as cohort:
                digests = [hashlib.sha256() for _ in lanes] if args.logit_digest else [None] * len(lanes)
                for lane, prompt, digest in zip(lanes, prompts, digests, strict=True):
                    lane.prefill_width = widths[name]
                    native = cohort.enter_context(lane.loader.lane(
                        library, len(prompt) + args.generate, profile, args.layer_cut))
                    lane.step = cohort.enter_context(token_step(
                        args, library, lane.loader, native, inspect=digest.update if digest else None))
                for owner, child in zip(attention, other, strict=True):
                    share = owner.lib.ifn_small_cuda_sequence_share_dense
                    share.argtypes = [C.c_void_p, C.c_void_p]
                    owner.check(share(child.sequence, owner.sequence))
                # Join both workers before closing any mapping, lane or CUDA buffer.
                pool = (cohort.enter_context(ThreadPoolExecutor(max_workers=2))
                        if args.pipeline != "serial" else None)
                run = run_pair(pool, lanes, prompts, args.generate, eos, args.pipeline == "mixed")
                if args.logit_digest:
                    run["logits_sha256"] = [digest.hexdigest() for digest in digests]
                run["tiers"] = [cache.report() for cache in caches]
                runs[name].append(run)
                wall = run["wall"]
                print(f"{name} pair {iteration + 1}: {wall['tokens']} outputs in {wall['seconds']:.3f}s",
                      flush=True)
    for name, width in widths.items():
        report = dict(mode=args.pipeline, prompts=prompts, layer_cut=args.layer_cut, profile=args.profile,
                      prefill_width=width, device_route=args.device_route, refill_group=args.refill_group,
                      runs=runs[name])
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


def qualify(solo, pair):
    """Compare a captured cohort to two independent greedy requests."""
    prompts = [solo["prompt_ids"], solo["alternate_prompt_ids"]]
    if (pair["prompts"] != prompts or pair["layer_cut"] != solo["layer_cut"]
            or pair["mode"] not in ("serial", "overlap", "mixed")):
        raise ValueError("Mismatched Small pipeline control")
    expected = [r["tokens"] for r in solo["runs"]]
    if len(expected) != 2 or any(len(ids) < 2 for ids in expected) or len(pair["runs"]) < 2:
        raise ValueError("Need two independent decode sequences and a warm pair")
    digests = [r.get("logits_sha256") for r in solo["runs"]]
    if any(d is not None for d in digests) and not all(
            isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d)
            for d in digests):
        raise ValueError("Incomplete independent logit digests")
    totals = {"prefill": sum(map(len, prompts)), "decode": sum(map(len, expected)) - 2}
    if pair["mode"] == "mixed":
        totals.clear()  # No disjoint phase durations under mixed scheduling.
    if pair["mode"] == "mixed" or "wall" in pair["runs"][0]:
        totals["wall"] = sum(map(len, expected))
    rates = {name: [] for name in totals}
    for i, run in enumerate(pair["runs"]):
        if run["tokens"] != expected:
            raise ValueError(f"Different greedy tokens for pair {i + 1}")
        if run.get("logits_sha256") != (digests if digests[0] else None):
            raise ValueError(f"Different or missing logit digest for pair {i + 1}")
        if ("wall" in run) != ("wall" in totals):
            raise ValueError("Inconsistent wall timing")
        for name, count in totals.items():
            phase_result = run[name]
            seconds = phase_result["seconds"]
            if phase_result["tokens"] != count or not 0 < seconds < float("inf"):
                raise ValueError(f"Invalid {name} timing for pair {i + 1}")
            if pair["mode"] != "serial" and not 0 < phase_result["overlap_lower_seconds"] <= seconds:
                raise ValueError(f"No measured {name} overlap for pair {i + 1}")
            if name == "wall":
                for ids, ttft, intervals in zip(expected, phase_result["ttft"], run["intervals"], strict=True):
                    if (len(intervals) != len(ids) - 1 or not 0 < ttft <= seconds
                            or any(not 0 < t <= seconds for t in intervals)
                            or ttft + sum(intervals) > seconds + 1e-8):
                        raise ValueError("Invalid request timeline")
            if i:
                rates[name].append(count / seconds)
    return rates


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from statistics import median

    parser = argparse.ArgumentParser(description="Check paired generations and report warm tok/s")
    parser.add_argument("solo", type=Path)
    parser.add_argument("pairs", type=Path, nargs="+")
    args = parser.parse_args()
    control = json.loads(args.solo.read_text())
    for path in args.pairs:
        rates = qualify(control, json.loads(path.read_text()))
        print(path, {key: median(values) for key, values in rates.items()})
