"""Small two-stage qualification. One execution lock per device, one history per request."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import hashlib
from itertools import product
import json
from threading import Lock
from time import monotonic

from inkling2_small_ranges import mark


class Lane:
    """The native frame is already host-visible at the layer cut."""

    def __init__(self, locks, banks, prefill_width=1):
        self.prompt_last = False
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
        # Native stage one hands off one private frame per row.
        # Switch both the device lock and borrowed expert bank exactly once.
        self.remaining -= 1
        if self.remaining:
            return
        self.release()
        self.acquire(1)

    def advance(self, token, predict):
        frames = len(token) if isinstance(token, list) else 1
        if not 1 <= frames <= self.prefill_width:
            raise ValueError("Invalid pipeline chunk width")
        return self.execute(frames, self.step, token, predict)

    def execute(self, frames, step, *args):
        self.remaining = frames
        self.acquire(0)
        try:
            result = step(*args)
            if self.remaining or self.stage != 1:
                raise RuntimeError("Incomplete Small pipeline handoff")
            return result
        finally:
            if self.stage is not None:
                self.release()

    def prefill(self, prompt):
        from inkling2_small_verify import first_token

        self.tokens = [first_token(self.advance, prompt, self.prefill_width, self.prompt_last)]
        self.emitted = monotonic()
        return self.emitted

    def emit(self, token):
        self.tokens.append(token)
        now = monotonic()
        self.intervals.append(now - self.emitted)
        self.emitted = now

    def decode(self, limit, eos):
        self.intervals = []
        self.finish(limit, eos)

    def finish(self, limit, eos):
        while len(self.tokens) < limit and self.tokens[-1] not in eos:
            self.emit(self.advance(self.tokens[-1], True))

    def decode_with(self, peer, limit, eos):
        self.intervals, peer.intervals = [], []
        while (len(self.tokens) < limit and len(peer.tokens) < limit and
               self.tokens[-1] not in eos and peer.tokens[-1] not in eos):
            left, right = self.execute(2, self.paired, self.tokens[-1], peer.tokens[-1])
            self.emit(left)
            peer.emit(right)
        # One request may have stopped. Never advance its state as padding.
        self.finish(limit, eos)
        peer.finish(limit, eos)


def phase(pool, lanes, work, stride=1):
    for lane in lanes:
        lane.spans.clear()
    start = monotonic()
    if pool:
        futures = [pool.submit(work, i, lane) for i, lane in enumerate(lanes) if i % stride == 0]
        results = [f.result() for f in futures]
    else:
        results = [work(i, lane) for i, lane in enumerate(lanes) if i % stride == 0]
    elapsed = monotonic() - start
    # Stage ownership includes callbacks and transfers. This lower bound
    # on concurrent ownership makes no claim about overlapping GPU kernels.
    busy = sum(end - begin for lane in lanes for _, begin, end in lane.spans)
    return dict(seconds=elapsed, overlap_lower_seconds=max(0, busy - elapsed)), results, start


STAGE_TIMINGS = ("pread_ns", "pageable_ns", "pin_ns", "wait_ns", "upload_call_ns")


def expert_counters(caches, banks):
    """Cumulative traffic at a phase boundary, with both stages quiescent."""
    # Worker intervals may overlap. Storage accounting is process-wide.
    storage = banks[0].storage_bytes() if banks else None
    return dict(**({} if storage is None else {"process_storage_read_bytes": storage}),
                pread_ns=sum(b.read_ns for b in banks), pageable_ns=sum(b.pageable_ns for b in banks),
                pin_ns=sum(b.pin_ns for b in banks), wait_ns=sum(b.wait_ns for b in banks),
                upload_call_ns=sum(c.upload_call_ns for c in caches),
                hits=sum(c.hits for c in caches), misses=sum(c.misses for c in caches),
                upload_bytes=sum(c.uploaded for c in caches),
                lookahead_bytes=sum(c.lookahead_bytes for c in caches),
                pinned_upload_bytes=sum(c.pinned_uploads for c in caches),
                evictions=sum(c.evictions for c in caches), reused_slots=sum(c.reused for c in caches),
                ram_hits=sum(b.hits for b in banks), ram_misses=sum(b.misses for b in banks),
                pread_bytes=sum(b.read_bytes for b in banks))


def first_gap_ownership(lanes, ready):
    """Intersect the first decode's stage waits with peer prompt ownership.

    In mixed mode phase() retains both prompt and decode spans. Lock
    acquisition includes dispatch overhead, so report only actual overlap
    with another lane's prompt as evidence of contention.
    """
    result = []
    for i, lane in enumerate(lanes):
        if not lane.intervals:
            result.append(None)
            continue
        first = [(stage, start, end) for stage, start, end in lane.spans
                 if start >= ready[i]][:2]
        if [stage for stage, _, _ in first] != [0, 1]:
            raise ValueError("Incomplete first decode handoff")
        cursor = ready[i]
        overlap = []
        for stage, start, end in first:
            # Release of stage zero precedes acquisition of stage one.
            busy = sum(max(0, min(stop, start) - max(begin, cursor))
                       for j, peer in enumerate(lanes) if i != j
                       for device, begin, stop in peer.spans
                       if device == stage and stop <= ready[j])
            if not cursor <= start <= end or busy > start - cursor + 1e-8:
                raise ValueError("Inconsistent stage ownership")
            overlap.append(busy)
            cursor = end
        if cursor > ready[i] + lane.intervals[0] + 1e-8:
            raise ValueError("Decode outlasted first emission interval")
        result.append(overlap)
    return result


def run_pair(pool, lanes, prompts, limit, eos, mixed, paired=False, counters=None, joint=None):
    """Time a cohort from dispatch to completion, including any barrier."""
    if paired and (mixed or len(lanes) % 2):
        raise ValueError("Paired decode requires an even cohort and completed prefills")

    def generate(i, lane):
        if mixed:
            lane.admitted = monotonic()
        try:
            if joint and len(joint) == 2 and i >= 2:
                if not joint[0].second_stage.wait(timeout=180) or joint[0].ready.broken:
                    raise RuntimeError("Leading prompt pair failed to hand off")
            ready = lane.prefill(prompts[i])
        except BaseException:
            if joint:
                for group in joint:
                    group.ready.abort()
                    group.second_stage.set()
            raise
        if mixed:
            lane.decode(limit, eos)
        return ready

    initial = counters() if counters else None
    with mark(b"ifn_mixed" if mixed else b"ifn_prompt"):
        first, ready, start = phase(pool, lanes, generate)
    run = {}
    if joint:
        if any(group.layer != 48 for group in joint):
            raise RuntimeError("Incomplete joint prompt")
        first["joint_layers"] = sum(group.layer for group in joint)
    if mixed:
        wall = first
        wall["queue_s"] = [lane.admitted - start for lane in lanes]
    else:
        boundary = counters() if counters else None
        with mark(b"ifn_decode"):
            if paired:
                decode, _, _ = phase(pool, lanes, lambda i, lane: lane.decode_with(lanes[i + 1], limit, eos), 2)
            else:
                decode, _, _ = phase(pool, lanes, lambda i, lane: lane.decode(limit, eos))
        wall = dict(seconds=monotonic() - start,
                    overlap_lower_seconds=first["overlap_lower_seconds"] + decode["overlap_lower_seconds"])
        first["tokens"] = sum(map(len, prompts))
        decode["tokens"] = sum(len(lane.intervals) for lane in lanes)
        run.update(prefill=first, decode=decode)
    if counters:
        end = counters()
        def delta(a, b):
            return {k: b[k] - a[k] for k in a}
        wall["experts"] = delta(initial, end)
        if not mixed:
            first["experts"] = delta(initial, boundary)
            decode["experts"] = delta(boundary, end)
    wall["tokens"] = sum(len(lane.tokens) for lane in lanes)
    wall["ttft"] = [t - start for t in ready]
    if mixed:
        run["first_gap_peer_prefill_s"] = first_gap_ownership(lanes, ready)
    else:
        first["ttft"] = wall["ttft"]
    run.update(wall=wall, tokens=[lane.tokens for lane in lanes],
               intervals=[lane.intervals for lane in lanes])
    return run


def split_budget(total, capacities):
    """Keep equal shares unless a stage cannot use its half."""
    left, right = capacities
    if min(total, left, right) < 0:
        raise ValueError("Negative Small stage budget")
    usable = min(total, left + right)
    first = max(usable - right, min(left, usable // 2))
    return first, usable - first


def benchmark(args, library, profile, shards, cuda, attention, caches, bind, token_step):
    from inkling2_small_text import CudaAttention, ExpertRAM, expert_capacity

    panel = list(args.prompts)
    lane_count = args.pipeline_requests
    if not args.prompt_turnover and lane_count == 4 and len(panel) == 2:
        panel += panel[::-1]
    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    widths = {"pipeline": args.prefill_width}
    if args.compare_prefill:
        widths = {"before": 1, **widths, "after": 1}
    if args.compare_decode or args.compare_reuse:
        widths = dict.fromkeys(("before", "pipeline", "after"), args.prefill_width)
    runs = {name: [] for name in widths}
    with ExitStack() as stack:
        # Distinct LRUs avoid sharing borrowed RAM expert views between stages.
        capacities = [expert_capacity(shards, a.first, a.end) for a in attention]
        budgets = split_budget(args.expert_ram_mib << 20, capacities)
        pins = split_budget(args.expert_pinned_mib << 20, budgets)
        banks = [ExpertRAM(ram, pin, gpu, pin_after=args.pin_after_mib << 19,
                           pin_layers=args.pin_layers, lazy_pages=args.lazy_pages)
                 for ram, pin, gpu in zip(budgets, pins, cuda, strict=True)]
        for bank in banks:
            stack.callback(bank.files.close)
        if args.prompt_reads:
            for bank, capacity in zip(banks, capacities, strict=True):
                bank.enable_reads(capacity, args.prompt_read_depth)
        if args.expert_lookahead:
            for cache in caches:
                cache.enable_lookahead(stack)
        locks = [Lock() for _ in attention]
        lanes = [Lane(locks, banks, args.prefill_width) for _ in range(lane_count)]
        devices = [attention] + [[CudaAttention(args.cuda_attention, a.gpu, a.first, a.end)
                                  for a in attention] for _ in lanes[1:]]
        for lane, states in zip(lanes, devices, strict=True):
            lane.loader = bind(args, shards, None, cuda, states, caches, lane)
            stack.callback(lane.loader.layer_files.close)
        for iteration, name in product(range(args.repeat), widths):
            start = iteration * lane_count if args.prompt_turnover else 0
            prompts = panel[start:start + lane_count]
            # All work from the previous cohort has joined. Preserve both LRUs.
            if iteration and args.frequency_reset:
                for cache in caches:
                    cache.frequency.reset(cache.entries)
            if args.compare_reuse:
                for cache in caches:
                    cache.reuse_slots = name == "pipeline"
            with ExitStack() as cohort:
                digests = [hashlib.sha256() for _ in lanes] if args.logit_digest else [None] * len(lanes)
                paired = args.compare_decode and (args.joint_decode or name == "pipeline")
                grouped = args.joint_decode and name == "pipeline"
                natives = [cohort.enter_context(lane.loader.lane(
                    library, len(prompt) + args.generate, profile, args.layer_cut))
                    for lane, prompt in zip(lanes, prompts, strict=True)]
                for children in devices[1:]:
                    for owner, child in zip(attention, children, strict=True):
                        share = owner.lib.ifn_small_cuda_sequence_share_dense
                        share.argtypes = [C.c_void_p, C.c_void_p]
                        owner.check(share(child.sequence, owner.sequence))
                joint = None
                if args.joint_prompt:
                    from inkling2_small_joint import JointPrompt
                    width = args.joint_prompt
                    joint = [JointPrompt(lanes[i:i+width], caches, args.layer_cut, args.prefill_width)
                             for i in range(0, len(lanes), width)]
                    for group in joint:
                        for i in range(width):
                            group.attach(cohort, i)
                for i, lane in enumerate(lanes):
                    lane.prompt_last = args.prompt_last
                    lane.prefill_width = widths[name]
                    peer = None
                    if paired and i % 2 == 0:
                        peer = (natives[i + 1], lanes[i + 1].loader, digests[i + 1].update, grouped)
                    step = cohort.enter_context(token_step(
                        args, library, lane.loader, natives[i], peer=peer,
                        inspect=digests[i].update if digests[i] else None))
                    if peer:
                        lane.step, lane.paired = step
                    else:
                        lane.step = step
                        lane.paired = None
                # Join all workers before closing any mapping, lane or CUDA buffer.
                pool = (cohort.enter_context(ThreadPoolExecutor(max_workers=args.mixed_workers or len(lanes)))
                        if args.pipeline != "serial" else None)
                run = run_pair(pool, lanes, prompts, args.generate, eos, args.pipeline == "mixed",
                               paired, lambda: expert_counters(caches, banks), joint)
                if args.logit_digest:
                    run["logits_sha256"] = [digest.hexdigest() for digest in digests]
                run["tiers"] = [cache.report() for cache in caches]
                run["peak_pinned_bytes"] = [bank.peak_locked for bank in banks]
                run["expert_ram"] = [dict(budget_bytes=bank.budget, pinned_budget_bytes=bank.pinned_budget,
                                          pin_after_bytes=bank.pin_after,
                                          prefetched_bytes=bank.prefetched,
                                          peak_bytes=bank.peak_resident, evictions=bank.evictions,
                                          pread_bytes=bank.read_bytes) for bank in banks]
                runs[name].append(run)
                wall = run["wall"]
                print(f"{name} cohort {iteration + 1}: {wall['tokens']} outputs in {wall['seconds']:.3f}s",
                      flush=True)
    for name, width in widths.items():
        report = dict(mode=args.pipeline, prompts=panel,
                      turnover_width=lane_count if args.prompt_turnover else 0,
                      layer_cut=args.layer_cut, profile=args.profile,
                      prompt_post=args.prompt_post,
                      resident_constants=args.resident_constants,
                      decode_overlap=args.decode_overlap, attention_post=args.attention_post,
                      decode_post=getattr(args, "decode_post", False),
                      prompt_last=args.prompt_last, prompt_reads=args.prompt_reads, prompt_read_depth=args.prompt_read_depth,
                      lazy_pages=args.lazy_pages,
                      retain_dense=args.retain_dense,
                      paired_decode=args.compare_decode and (args.joint_decode or name == "pipeline"),
                      expert_ram_mib=args.expert_ram_mib, expert_pinned_mib=args.expert_pinned_mib,
                      expert_lookahead=args.expert_lookahead,
                      reuse_slots=args.reuse_slots or (args.compare_reuse and name == "pipeline"),
                      prefill_width=width, prompt_moe=args.prompt_moe, prompt_overlap=args.prompt_overlap,
                      prompt_reuse=args.prompt_reuse, frequency_cache=args.frequency_cache,
                      frequency_reset=args.frequency_reset,
                      frequency_mru=getattr(args, "frequency_mru", False),
                      frequency_rows=args.frequency_rows, frequency_prefill_only=args.frequency_prefill_only,
                      device_route=args.device_route, refill_group=args.refill_group,
                      runs=runs[name])
        if args.mixed_workers:
            report["mixed_workers"] = args.mixed_workers
        if args.joint_decode:
            report["joint_decode"] = name == "pipeline"
        if args.joint_prompt:
            report["joint_prompt"] = True
            report["joint_width"] = args.joint_prompt
        if args.pin_layers:
            report["pin_layers"] = sorted(set(args.pin_layers))
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


def check_traffic(run, reuse):
    """Reject unaccounted uploads or recycling that the control did not request."""
    keys = ("hits", "misses", "upload_bytes", "evictions", "reused_slots",
            "ram_hits", "ram_misses", "pread_bytes")
    if "pinned_upload_bytes" in run["wall"].get("experts", {}):
        keys += ("pinned_upload_bytes",)
    if "lookahead_bytes" in run["wall"].get("experts", {}):
        keys += ("lookahead_bytes",)
    phases = ("prefill", "decode", "wall") if "prefill" in run else ("wall",)
    if any(k in run[name].get("experts", {}) for name in phases for k in STAGE_TIMINGS):
        keys += STAGE_TIMINGS
    if any("process_storage_read_bytes" in run[name].get("experts", {}) for name in phases):
        keys += ("process_storage_read_bytes",)
    for name in phases:
        counts = run[name].get("experts", {})
        if any(type(counts.get(k)) is not int or counts[k] < 0 for k in keys):
            raise ValueError("Invalid expert counters")
        pinned = counts.get("pinned_upload_bytes", 0)
        if type(pinned) is not int or not 0 <= pinned <= counts["upload_bytes"]:
            raise ValueError("Invalid pinned upload traffic")
        if counts.get("lookahead_bytes", 0) > pinned:
            raise ValueError("Invalid lookahead traffic")
        if counts["reused_slots"] > counts["evictions"] or (counts["reused_slots"] and not reuse):
            raise ValueError("Invalid slot reuse")
        if counts["misses"] != counts["ram_hits"] + counts["ram_misses"]:
            raise ValueError("Unaccounted device miss")
    if len(phases) == 3 and any(
            run["wall"]["experts"][k] != run["prefill"]["experts"][k] + run["decode"]["experts"][k]
            for k in keys):
        raise ValueError("Inconsistent phase traffic")


def check_banks(run, ram_mib, pinned_mib):
    banks = run.get("expert_ram", [])
    peaks = run.get("peak_pinned_bytes", [])
    if len(banks) != 2 or len(peaks) != 2:
        raise ValueError("Missing Small stage budget")
    for bank, pinned in zip(banks, peaks, strict=True):
        if not (0 <= pinned <= bank["pinned_budget_bytes"] <= bank["budget_bytes"]
                and pinned <= bank["peak_bytes"] <= bank["budget_bytes"]):
            raise ValueError("Exceeded Small stage budget")
    if (sum(b["budget_bytes"] for b in banks) > ram_mib << 20
            or sum(b["pinned_budget_bytes"] for b in banks) > pinned_mib << 20):
        raise ValueError("Exceeded Small host budget")


def qualify(solo, pair, *, require_warm_ram=False):
    """Compare each cohort lane to its independent greedy request."""
    prompts = solo.get("prompts", [solo["prompt_ids"], solo["alternate_prompt_ids"]])
    turnover = pair.get("turnover_width", 0)
    if turnover or solo.get("prompt_turnover"):
        if (type(turnover) is not int or turnover not in (2, 4, 8)
                or (turnover == 8 and (pair["mode"] != "overlap" or pair.get("paired_decode")))
                or len(prompts) != turnover * len(pair["runs"])
                or len(set(map(tuple, prompts))) != len(prompts) or not solo.get("prompt_turnover")):
            raise ValueError("Invalid turnover panel")
    elif len(prompts) not in (2, 4):
        raise ValueError("Expected two or four solo prompts")
    order = list(range(len(prompts)))
    if len(prompts) == 2 and len(pair["prompts"]) == 4:
        order += order[::-1]
    if (pair["prompts"] != [prompts[i] for i in order] or pair["layer_cut"] != solo["layer_cut"]
            or pair["mode"] not in ("serial", "overlap", "mixed")):
        raise ValueError("Mismatched Small pipeline control")
    expected = [r["tokens"] for r in solo["runs"]]
    if len(expected) != len(prompts) or any(len(ids) < 2 for ids in expected) or len(pair["runs"]) < 2:
        raise ValueError("Need one independent decode per prompt and a warm cohort")
    digests = [r.get("logits_sha256") for r in solo["runs"]]
    if any(d is not None for d in digests) and not all(
            isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d)
            for d in digests):
        raise ValueError("Incomplete independent logit digests")
    expected = [expected[i] for i in order]
    digests = [digests[i] for i in order]
    if turnover and not digests[0]:
        raise ValueError("Missing turnover logit digests")
    if pair.get("paired_decode") and (not digests[0] or pair["mode"] != "overlap"):
        raise ValueError("Missing paired decode control")
    workers = pair.get("mixed_workers")
    if workers is not None and (type(workers) is not int or workers not in (2, 4)
                                or pair["mode"] != "mixed" or turnover != 4):
        raise ValueError("Invalid mixed worker count")
    phases = [] if pair["mode"] == "mixed" else ["prefill", "decode"]
    if pair["mode"] == "mixed" or "wall" in pair["runs"][0]:
        phases.append("wall")
    rates = {name: [] for name in phases}
    if require_warm_ram and not {"expert_ram_mib", "expert_pinned_mib", "reuse_slots"} <= pair.keys():
        raise ValueError("Missing warm RAM evidence")
    for i, run in enumerate(pair["runs"]):
        if "expert_ram_mib" in pair:
            check_banks(run, pair["expert_ram_mib"], pair["expert_pinned_mib"])
        if "reuse_slots" in pair:
            check_traffic(run, pair["reuse_slots"])
        if require_warm_ram:
            # One cold cohort may populate both private banks. Every later
            # device miss must be served from those same host payloads.
            traffic = run["wall"]["experts"]
            if i and (traffic["ram_misses"] or traffic["pread_bytes"]):
                raise ValueError(f"Warm RAM miss or read in cohort {i + 1}")
            for bank in run["expert_ram"]:
                if bank.get("evictions") != 0 or bank.get("pread_bytes") != bank["peak_bytes"]:
                    raise ValueError("Expert bank failed RAM residency")
            reads = [bank["pread_bytes"] for bank in run["expert_ram"]]
            if not i:
                cold_reads = reads
                if sum(reads) != traffic["pread_bytes"] or not all(reads):
                    raise ValueError("Missing cold RAM fill")
            elif reads != cold_reads:
                raise ValueError("Warm RAM bank reads changed")
        cohort = slice(i * turnover, (i + 1) * turnover) if turnover else slice(None)
        outputs = expected[cohort]
        if run["tokens"] != outputs:
            raise ValueError(f"Different greedy tokens for pair {i + 1}")
        if run.get("logits_sha256") != (digests[cohort] if digests[0] else None):
            raise ValueError(f"Different or missing logit digest for pair {i + 1}")
        if ("wall" in run) != ("wall" in rates):
            raise ValueError("Inconsistent wall timing")
        generated = sum(map(len, outputs))
        counts = dict(prefill=sum(map(len, pair["prompts"][cohort])),
                      decode=generated - len(outputs), wall=generated)
        for name in rates:
            count = counts[name]
            phase_result = run[name]
            seconds = phase_result["seconds"]
            if phase_result["tokens"] != count or not 0 < seconds < float("inf"):
                raise ValueError(f"Invalid {name} timing for pair {i + 1}")
            single_pair = name == "decode" and pair.get("paired_decode") and len(outputs) == 2
            overlap = phase_result["overlap_lower_seconds"]
            if single_pair and overlap != 0:
                raise ValueError("A single decode pair cannot overlap stages")
            joint = name == "prefill" and pair.get("joint_prompt")
            width = pair.get("joint_width", 4)
            if joint and (pair["mode"] != "overlap" or len(outputs) != 4 or width not in (2, 4)
                          or phase_result.get("joint_layers") != 48*(4//width) or not 0 <= overlap <= seconds):
                raise ValueError("Incomplete joint prompt evidence")
            if joint:
                windows = [tier["prompt_windows"] for tier in run.get("tiers", [])]
                if (pair["layer_cut"] != 24 or pair["prefill_width"] != 128
                        or any(len(prompt) != 128 for prompt in pair["prompts"][cohort])
                        or windows != [(i+1)*24*(4//width)]*2):
                    raise ValueError("Missing joint prompt windows")
            if pair["mode"] != "serial" and not (single_pair or (joint and width == 4)) and not 0 < overlap <= seconds:
                raise ValueError(f"No measured {name} overlap for pair {i + 1}")
            if name == "wall":
                if workers is not None:
                    check_admission(workers, phase_result, run["intervals"])
                for ids, ttft, intervals in zip(outputs, phase_result["ttft"], run["intervals"], strict=True):
                    if (len(intervals) != len(ids) - 1 or not 0 < ttft <= seconds
                            or any(not 0 < t <= seconds for t in intervals)
                            or ttft + sum(intervals) > seconds + 1e-8):
                        raise ValueError("Invalid request timeline")
            if i:
                rates[name].append(count / seconds)
    return rates


def check_admission(workers, wall, intervals):
    """Count active requests from worker entry through final emission."""
    events = []
    queued = wall.get("queue_s", [])
    if len(queued) != len(intervals):
        raise ValueError("Missing request admission times")
    for start, first, gaps in zip(queued, wall["ttft"], intervals, strict=True):
        if not 0 <= start < first:
            raise ValueError("Invalid request admission time")
        events.extend(((start, 1), (first + sum(gaps), -1)))
    active = 0
    for _, delta in sorted(events):
        active += delta
        if active > workers:
            raise ValueError("Exceeded active request bound")


def check_pair_windows(reports):
    """Reconcile both stages' cumulative expert windows in execution order."""
    if len(reports) != 3:
        raise ValueError("Need leading and trailing paired controls")
    controls = []
    for index, report in enumerate(reports):
        settings = report.copy()
        del settings["runs"]
        if (settings.pop("joint_decode", None) is not (index == 1)
                or settings.get("paired_decode") is not True or settings.get("turnover_width") != 4
                or settings.get("layer_cut") != 24 or settings.get("prefill_width") != 128
                or any(len(prompt) != 128 for prompt in settings["prompts"])):
            raise ValueError("Expected paired 24/24 decode and 128-row prompt windows")
        controls.append(settings)
    if controls[0] != controls[1] or controls[1] != controls[2]:
        raise ValueError("Mismatched paired controls")
    expected = 0
    for triple in zip(*(r["runs"] for r in reports), strict=True):
        for index, run in enumerate(triple):
            # One prompt window per lane and layer. A shorter member
            # retires at EOS, leaving a scalar tail with no joint windows.
            outputs = run["tokens"]
            expected += 24 * 4
            if index == 1:
                steps = sum(min(len(a), len(b)) - 1 for a, b in zip(outputs[::2], outputs[1::2]))
                if steps <= 0:
                    raise ValueError("No paired steps")
                expected += 24 * steps
            if [tier["prompt_windows"] for tier in run["tiers"]] != [expected, expected]:
                raise ValueError("Incorrect joint expert window count")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from statistics import median

    parser = argparse.ArgumentParser(description="Check paired generations and report warm tok/s")
    parser.add_argument("--require-warm-ram", action="store_true",
                        help="Require a cold fill, no RAM evictions and zero expert reads on repeats")
    parser.add_argument("--check-pair-windows", action="store_true")
    parser.add_argument("solo", type=Path)
    parser.add_argument("pairs", type=Path, nargs="+")
    args = parser.parse_args()
    control = json.loads(args.solo.read_text())
    reports = [json.loads(path.read_text()) for path in args.pairs]
    if args.check_pair_windows:
        check_pair_windows(reports)
    for path, report in zip(args.pairs, reports):
        rates = qualify(control, report, require_warm_ram=args.require_warm_ram)
        print(path, {key: median(values) for key, values in rates.items()})
