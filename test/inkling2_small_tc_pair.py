"""Small two-history TC experiment. Keep timing and scheduling separate from arithmetic."""

from math import ceil, isfinite
from time import monotonic


def rank_prompt(entries, demand):
    """Seed the eviction order from completed prompt counts with a stable LRU tie-break."""
    for key in sorted(entries, key=lambda k: demand[k[0]].get(k[1], 0)):
        entries.move_to_end(key)


def alternate(steps, records, limit, eos, start, pair=None):
    paired_steps = 0
    for record in records:
        record["emissions"] = [record["ttft"]]
    for _ in range(1, limit):
        if pair and all(r["tokens"][-1] not in eos for r in records):
            predictions = pair(*(r["tokens"][-1] for r in records))
            now = monotonic() - start
            for record, token in zip(records, predictions, strict=True):
                record["tokens"].append(token)
                record["emissions"].append(now)
            paired_steps += 1
            continue
        active = False
        for step, record in zip(steps, records, strict=True):
            tokens = record["tokens"]
            if tokens[-1] in eos:
                continue
            active = True
            tokens.append(step(tokens[-1], True))
            record["emissions"].append(monotonic() - start)
        if not active:
            break
    return paired_steps


def qualify(serial, trial, *, peer=False, window8k=False, stage_refill=False, width=2):
    """Match each independent history against the corresponding isolated execution."""
    def settings(panel):
        return {key: value for key, value in panel.items() if key not in ("runs", "tc_interleave", "tc_pair_attention")}

    def check_traffic(record, transitions):
        tiers = record["decode_expert_tiers"]
        if ([t["gpu"] for t in tiers] != [0, 1]
                or any(min(t["hits"], t["misses"], t["expert_upload_bytes"]) < 0
                       or (t["misses"] == 0) != (t["expert_upload_bytes"] == 0) for t in tiers)
                or sum(t["hits"] + t["misses"] for t in tiers) != 48 * 8 * transitions):
            raise ValueError("Invalid decode expert accounting")

    prompts = serial["prompts"]
    if width != 2 and (width not in (4, 8) or not stage_refill or not serial.get("prompt_turnover")):
        raise ValueError("Wider cohorts require staged independent histories")
    mode = trial.get("tc_interleave")
    if mode in ("dense", "joint", "stripe") and trial.get("tc_pair_attention", "legacy") not in ("legacy", "private-query-v1", "private-query-v2"):
        raise ValueError("Unexpected pair attention profile")
    if GROUP_ROWS.get(mode) == 4 and width != 8:
        raise ValueError("Expected two groups of four")
    if mode in GROUP_ROWS and (width not in (4, 8) or trial.get("tc_pair_attention") != "private-query-v2"):
        raise ValueError("Expected independent pairs with private queries")
    if mode not in ("scalar", "dense", "joint", "stripe", *GROUP_ROWS) or "tc_interleave" in serial:
        raise ValueError("Invalid interleaving mode")
    config = settings(trial)
    if window8k:
        if (mode != "stripe" or serial.get("expert_window_rows") != 16384
                or config.get("expert_window_rows") != 8192
                or config.get("prefill_width") != 8192 or any(not 0 < len(p) <= 8192 for p in prompts)):
            raise ValueError("Expected 16K and 8K reservations with single-window prompts")
        config["expert_window_rows"] = serial["expert_window_rows"]
    parallel = config.pop("tc_parallel_refill", False)
    if parallel and mode != "stripe":
        raise ValueError("Invalid parallel refill configuration")
    staged = "decode_stage" in config
    if stage_refill and (mode not in ("scalar", *GROUP_ROWS) or not staged or parallel or peer or window8k):
        raise ValueError("Expected independent scalar stage refill")
    if "decode_stage" in serial:
        raise ValueError("Expected an unstaged serial control")
    if staged:
        tag = config.pop("decode_stage")
        cpus = tag.get("cpus") if isinstance(tag, dict) else None
        digest = tag.get("sha256") if isinstance(tag, dict) else None
        if ((parallel is not True and not stage_refill) or not isinstance(cpus, list) or len(cpus) != 14
                or any(type(cpu) is not int or not 0 <= cpu < 1024 for cpu in cpus)
                or len(set(cpus)) != 14 or tag.get("pinned_mib") != 12 or tag.get("chunk_mib") != 1
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or not 0 <= config.get("expert_pinned_mib", -1) <= 61420):
            raise ValueError("Invalid paired staging configuration")
    if mode == "stripe":
        matched = ("stripe-prompt-count-slru90-match32-v1", "stripe-prompt-sqrt-lfu7-match32-v1")
        policies = ("stripe-lru-v1", "stripe-prompt-count-lru-v1", "stripe-prompt-count-slru90-v1",
                    "stripe-prompt-sqrt-lfu7-v1", *matched)
        if config.get("decode_eviction") in matched and not (
                parallel and config.get("reuse_slots")):
            raise ValueError("Slot matching requires parallel refill and slot reuse")
        if config.get("decode_eviction") not in policies or serial.get("decode_eviction") != "remote-layers-first-v1":
            raise ValueError("Invalid placement comparison")
        config["decode_eviction"] = serial["decode_eviction"]
    previous = [[0, 0], [0, 0]]
    if peer and config.pop("decode_peer", None) != "mixed-remote-hits-v1":
        raise ValueError("Missing remote expert profile")
    expected_prompts = len(serial["runs"]) if serial.get("prompt_turnover") else 2
    if ("decode_peer" in serial or settings(serial) != config or len(prompts) != expected_prompts
            or len(set(map(tuple, prompts))) != expected_prompts
            or trial.get("frame_mode") != "device_rows" or not trial["cache"].get("no_peer_access")
            or trial.get("continuation") != "scalar-layer-owner-v1"
            or len(trial["runs"]) < 2 or len(serial["runs"]) != width * len(trial["runs"])):
        raise ValueError("Mismatched Small TC controls")
    for i, run in enumerate(trial["runs"]):
        if run["swap_bytes"] != [0, 0, 0] or len(run["lanes"]) != width:
            raise ValueError("Invalid pair or swapped TC process")
        for j, lane in enumerate(run["lanes"]):
            control = serial["runs"][width*i+j]
            if control["prompt_swap_bytes"] != [0, 0] or control["decode_swap_bytes"] != [0, 0]:
                raise ValueError("Swapped TC control")
            delays = control["decode_seconds"]
            if (len(delays) != len(control["tokens"]) - 1
                    or any(not isfinite(t) or t <= 0 for t in [control["prefill_seconds"], *delays])):
                raise ValueError("Invalid serial timings")
            check_traffic(control, len(delays))
            if any(t.get("staged_upload_bytes", 0) for t in control["decode_expert_tiers"]):
                raise ValueError("Unexpected staged serial uploads")
            if staged:
                check_prompt_tiers(lane)
            for key in ("tokens", "prefill_logits_sha256", "logits_sha256", "tc_picks"):
                if lane[key] != control[key]:
                    raise ValueError(f"{key} mismatch in pair {i}, lane {j}")
            for key in ("prefill_logits_sha256", "logits_sha256"):
                if len(lane[key]) != 64 or any(c not in "0123456789abcdef" for c in lane[key]):
                    raise ValueError("Invalid logit digest")
            if (len(lane["tc_picks"]) != 2 or min(lane["tc_picks"]) < 0
                    or sum(lane["tc_picks"]) != len(prompts[(width*i+j) % len(prompts)]) * 48 * 8):
                raise ValueError("Incomplete TC dispatch")
            times = lane["emissions"]
            if (not 1 <= len(times) == len(lane["tokens"]) <= trial["generate"]
                    or times[0] != lane["ttft"] or not 0 < lane["prefill_seconds"] <= times[0]
                    or not 0 < run["decode_seconds"] < run["wall_seconds"] < float("inf")
                    or times[-1] > run["wall_seconds"]
                    or any(not a < b for a, b in zip(times, times[1:]))):
                raise ValueError("Invalid emission timeline")
        check_traffic(run, sum(len(lane["emissions"]) - 1 for lane in run["lanes"]))
        for t in run["decode_expert_tiers"]:
            copied = t.get("staged_upload_bytes", 0)
            if staged:
                pinned = t["pinned_upload_bytes"]
                if copied <= 0 or pinned < 0 or copied + pinned != t["expert_upload_bytes"]:
                    raise ValueError("Invalid paired staging traffic")
            elif copied:
                raise ValueError("Undeclared staged uploads")
        if width > 2:
            # Lanes race for the two owners after the ordered prompt pass.
            # Only the individual emission timelines have a fixed order.
            starts = [lane["ttft"] for lane in run["lanes"]]
            if any(a >= b for a, b in zip(starts, starts[1:])) or "peer_cumulative" in run:
                raise ValueError("Unexpected multi-history dispatch")
            if mode in GROUP_ROWS:
                check_pair_groups(run, GROUP_ROWS[mode])
            elif run["paired_steps"] != 0 or "shared_picks" in run or "decode_tiles" in run:
                raise ValueError("Unexpected multi-history dispatch")
            check_local_stages(trial, run, width)
            continue
        left, right = (lane["emissions"] for lane in run["lanes"])
        if peer:
            counters = run.get("peer_cumulative", [])
            if len(counters) != 2:
                raise ValueError("Missing remote expert counters")
            for (groups, rows), (g, r) in zip(counters, previous, strict=True):
                if not 0 <= groups - g <= rows - r <= 8 * (groups - g):
                    raise ValueError("Invalid remote work")
            if sum(a - b for (a, _), (b, _) in zip(counters, previous)) > 48 * (len(left) + len(right) - 2):
                raise ValueError("Excess remote work")
            previous = counters
        elif "peer_cumulative" in run:
            raise ValueError("Unexpected remote work")
        expected = min(len(left), len(right)) - 1 if mode in ("dense", "joint", "stripe") else 0
        if mode in ("joint", "stripe"):
            if mode == "stripe" and not 0 < run.get("remote_picks", 0) <= 2 * 48 * 8 * expected:
                raise ValueError("Missing striped execution")
            if parallel and not 0 < run.get("parallel_refills", 0) <= 48 * expected:
                raise ValueError("Missing parallel refill")
            shared = run.get("shared_picks", -1)
            picks = 48 * 8 * expected
            if (peer or not 0 <= shared <= picks or run.get("decode_tiles") !=
                    dict(single=2 * (picks - shared), pair=shared, tc_picks=0)):
                raise ValueError("Invalid joint expert count")
        if run["paired_steps"] != expected or (mode in ("dense", "joint", "stripe") and not expected):
            raise ValueError("Missing paired execution")
        if (any(a != b for a, b in zip(left[1:expected+1], right[1:expected+1]))
                or left[0] >= right[0] or (not expected and any(a >= b for a, b in zip(left, right)))
                or any(b >= a for b, a in zip(right, left[1:]))):
            raise ValueError("Out-of-order independent steps")

        if stage_refill:
            check_local_stages(trial, run)

    if peer and not any(rows for _, rows in previous):
        raise ValueError("No remote execution")


def prefetch_comparison(serial, control, candidate, *, sequential=None):
    """Compare the two isolated alternating-layer fixtures against one serial oracle."""
    previous = "previous-window-yield-v1"
    if (control.get("prompt_prefetch") != previous
            or candidate.get("prompt_prefetch") != "pair-next-layer-yield-v1"
            or control.get("tc_interleave") != "stripe" or not control.get("prompt_turnover")
            or control.get("prefetch_min_rows") != 8192 or control.get("generate") != 128
            or list(map(len, control["prompts"])) != [8192, 8191] + [8192] * 4):
        raise ValueError("Expected matched alternating-layer prefetch arms")
    def settings(panel):
        return {k: v for k, v in panel.items() if k not in ("runs", "prompt_prefetch")}
    if settings(candidate) != settings(control):
        raise ValueError("Other prefetch arm settings differ")
    # The original comparison uses a 16K serial build. A three-way
    # timing comparison requires a matching 8K reservation throughout.
    arms = [("control", control), ("candidate", candidate)]
    if sequential is not None:
        if (control.get("expert_window_rows") != 8192 or control.get("prefill_width") != 8192
                or settings(sequential) != settings(control) or sequential.get("prompt_prefetch") != previous):
            raise ValueError("Expected matched sequential 8K arm")
        arms.insert(0, ("sequential", sequential))
    for name, panel in arms:
        qualify(serial, dict(panel, prompt_prefetch=previous), window8k=sequential is None)
        for run in panel["runs"]:
            if (run["paired_steps"] != panel["generate"] - 1
                    or sum(r["prefill_seconds"] for r in run["lanes"]) + run["decode_seconds"] > run["wall_seconds"]):
                raise ValueError("Incomplete paired workload")
            for lane in run["lanes"]:
                if lane.get("schedule") != (None if name == "sequential" else "lockstep-48-v1"):
                    raise ValueError("Invalid prefill schedule")
                check_prompt_tiers(lane)
    return {name: pair_summary(panel) for name, panel in arms}


def check_prompt_tiers(lane):
    tiers = lane["prefill_expert_tiers"]
    if ([t["gpu"] for t in tiers] != [0, 1]
            or any(min(t["hits"], t["misses"]) < 0 or t["hits"] + t["misses"] != n
                   or t["staged_upload_bytes"] or not 0 <= t["pinned_upload_bytes"] <= t["expert_upload_bytes"]
                   for t, n in zip(tiers, lane["tc_picks"], strict=True))):
        raise ValueError("Invalid prefill counters")


def pair_summary(panel):
    lanes = [r for pair in panel["runs"][1:] for r in pair["lanes"]]
    return dict(**warm_rates(panel), ttft=[r["ttft"] for r in lanes],
                second_token=[r["emissions"][1] for r in lanes],
                last_token=[r["emissions"][-1] for r in lanes],
                prompt_upload_gib=sum(t["expert_upload_bytes"] for r in lanes
                                      for t in r["prefill_expert_tiers"]) / 2**30)


STAGE_TRIAL = {2: "two-stage-handoff-v1", 4: "four-history-pipeline-v1", 8: "eight-history-pipeline-v1"}
PAIR_TRIAL = {4: "two-pair-pipeline-v1", 8: "four-pair-pipeline-v1"}


QUARTET_TRIALS = {"stage-quartets": "two-quartet-experiment",
                  "stage-quartets-split": "two-quartet-split-experiment"}
GROUP_ROWS = {"stage-pairs": 2, **dict.fromkeys(QUARTET_TRIALS, 4)}


def check_pair_groups(run, rows=2):
    """Private attention pairs can share one expert dispatch across two pairs."""
    steps = 0
    for a, b in zip(run["lanes"][::2], run["lanes"][1::2], strict=True):
        if a["emissions"][1:] != b["emissions"][1:]:
            raise ValueError("Pair partners must emit together")
        steps += len(a["emissions"]) - 1
    shared = run.get("shared_picks")
    picks = 48 * 8 * steps
    if rows == 4:
        lanes = run["lanes"]
        if any(lanes[i]["emissions"][1:] != lanes[i+2]["emissions"][1:] for i in (0, 4)):
            raise ValueError("Quartet partners must emit together")
        tiles = run.get("decode_tiles")
        if not isinstance(tiles, dict) or set(tiles) != {"single", "pair", "quad", "tc_picks"}:
            raise ValueError("Missing or unexpected quartet tile widths")
        single, pair, quad, triples = tiles["single"], tiles["pair"], tiles["quad"], run.get("triples")
        if run.get("stage_trial") == QUARTET_TRIALS["stage-quartets-split"] and (quad or triples):
            raise ValueError("Pairs cannot share projections across dispatches")
        # Three equal picks produce one pair tile plus one scalar tile.
        if (steps <= 0 or type(run.get("paired_steps")) is not int or run["paired_steps"] != steps
                or any(type(n) is not int or n < 0 for n in (single, pair, quad, triples, shared))
                or triples > min(single, pair) or tiles["tc_picks"] != 0
                or single + 2*pair + 4*quad != 2*picks or pair + 3*quad + triples != shared):
            raise ValueError("Inconsistent quartet expert dispatch")
        return
    if (steps <= 0 or type(run.get("paired_steps")) is not int or run["paired_steps"] != steps
            or type(shared) is not int
            or not 0 <= shared <= picks or run.get("decode_tiles") !=
            dict(single=2 * (picks - shared), pair=shared, tc_picks=0)):
        raise ValueError("Inconsistent local pair dispatch")


def stage_ownership(run, width=2, *, paired=False, rows=None):
    """Check exclusive stage intervals and measure concurrent ownership, not GPU busy time."""
    spans = run["stage_spans"]
    if rows is None:
        rows = 2 if paired else 1
    if rows not in (1, 2, 4) or (paired and rows != 2):
        raise ValueError("Invalid stage grouping")
    owners = run["lanes"][::rows]
    tag = (PAIR_TRIAL if rows == 2 else STAGE_TRIAL).get(width)
    if rows == 4:
        tag = run.get("stage_trial") if width == 8 and run.get("stage_trial") in QUARTET_TRIALS.values() else None
    if (not tag or len(spans) != len(owners)
            or len(run["lanes"]) != width or run.get("stage_trial") != tag):
        raise ValueError("Unexpected staged history count or protocol")
    start = run["wall_seconds"] - run["decode_seconds"]
    stages = [[], []]
    head_delay = 0.
    for history, lane in zip(spans, owners, strict=True):
        times = lane["emissions"]
        if len(history) != 3 * (len(times) - 1):
            raise ValueError("Missing ownership interval")
        for i, (stage, begin, end) in enumerate(history):
            step, phase = divmod(i, 3)
            lower = history[i-1][2] if phase else max(start, times[step])
            if (type(stage) is not int or stage != (0, 1, 0)[phase] or not lower <= begin < end <= times[step+1]
                    or not isfinite(end)):
                raise ValueError("Invalid ownership order or emission boundary")
            if phase == 2:
                head_delay += begin - lower
            stages[stage].append((begin, end))

    # The two lists have disjoint intervals internally. Intersect them
    # once so time with both stages held is counted only once.
    for intervals in stages:
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("Conflicting ownership on one stage")
    held = [sum(b - a for a, b in seq) for seq in stages]
    both = 0.
    i = j = 0
    while i < len(stages[0]) and j < len(stages[1]):
        a, b = stages[0][i]
        c, d = stages[1][j]
        both += max(0., min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    if not both:
        raise ValueError("No concurrent stage ownership")
    report = dict(held_s=held, both_s=both, neither_s=run["decode_seconds"] - sum(held) + both,
                  head_reacquire_s=head_delay)
    if "handoff_complete" in run or "release_policy" in run:
        report.update(handoff_budget(run, rows))
    return report


def handoff_budget(run, rows=1):
    """Split verified stage spans at synchronous copy completion, before waiting for stage one."""
    completions = run.get("handoff_complete")
    if (run.get("release_policy") not in ("coupled", "early")
            or not isinstance(completions, list) or len(completions) != len(run["stage_spans"])):
        raise ValueError("Missing handoff instrumentation")
    first = second = head = retained = waiting = 0.
    count = 0
    for history, stamps in zip(run["stage_spans"], completions, strict=True):
        if not isinstance(stamps, list) or len(stamps) * 3 != len(history):
            raise ValueError("Missing handoff completion")
        for i, done in enumerate(stamps):
            (_, begin, release), (_, acquire, end), (_, resume, finish) = history[3*i:3*i+3]
            if type(done) not in (int, float) or not begin < done <= release:
                raise ValueError("Handoff outside first stage")
            first += done - begin
            retained += release - done
            waiting += acquire - done
            second += end - acquire
            head += finish - resume
            count += rows
    # Optimistic bound at fixed measured service costs. Ignore all queueing
    # and assume perfect overlap between devices with exclusive ownership.
    return dict(transitions=count, first_s=first, second_s=second, head_s=head,
                retained_s=retained, handoff_wait_s=waiting,
                fixed_service_ceiling_tps=count / max(first + head, second))


def check_local_stages(panel, run, width=2):
    """The two device owners borrow a common non-evicting mapped bank."""
    if (panel.get("layer_cut") != 24 or panel["cache"].get("head_on_first") is not True
            or panel.get("expert_pinned_mib") != 0 or panel.get("pageable_backing") != "private-shard-willneed-v1"
            or any(run.get(key, {}).get("evictions") != 0 for key in ("prefill_ram", "decode_ram"))
            or "stage_spans" not in run or "remote_picks" in run or "parallel_refills" in run):
        raise ValueError("Invalid local stage configuration")
    transitions = sum(len(lane["tokens"]) - 1 for lane in run["lanes"])
    for tier in run["decode_expert_tiers"]:
        if (tier["hits"] + tier["misses"] != 24 * 8 * transitions or tier["pinned_upload_bytes"]
                or type(tier.get("reused_slots")) is not int or not 0 <= tier["reused_slots"] <= tier["misses"]):
            raise ValueError("Unexpected local stage traffic")
    return stage_ownership(run, width, rows=GROUP_ROWS.get(panel["tc_interleave"], 1))


def _stage_arm(ref, panel, alternating, overlap, cache=None, *, stage_refill=False, width=2):
    paired = width in PAIR_TRIAL and panel.get("tc_interleave") in GROUP_ROWS
    if not paired and (panel.get("tc_interleave") != "scalar" or "tc_pair_attention" in panel):
        raise ValueError("Expected independent scalar steps")
    qualify(ref, panel, stage_refill=stage_refill, width=width)
    tag = (PAIR_TRIAL if paired else STAGE_TRIAL)[width]
    tag = QUARTET_TRIALS.get(panel["tc_interleave"], tag)
    for run in panel["runs"]:
        if run.get("cache_trial") != cache or (cache is None and "cache_trial" in run):
            raise ValueError("Cache trial would confound stage comparison")
        if (run.get("stage_trial") != (tag if overlap else None)
                or sum(r["prefill_seconds"] for r in run["lanes"]) + run["decode_seconds"] > run["wall_seconds"]):
            raise ValueError("Incorrect stage tag or timing")
        for lane in run["lanes"]:
            if (lane.get("schedule") != ("lockstep-48-v1" if alternating else None)
                    or len(lane["tokens"]) != panel["generate"]
                    or not lane["ttft"] <= run["wall_seconds"] - run["decode_seconds"] < lane["emissions"][1]):
                raise ValueError("Incomplete or mistimed prompt schedule")
            check_prompt_tiers(lane)
    return pair_summary(panel)


def check_waves(run, quantum, steps):
    """Require both pairs to publish before the next wave begins either stage."""
    if type(run.get("decode_wave_steps")) is not int or run["decode_wave_steps"] != quantum:
        raise ValueError("Inconsistent decode wave size")
    previous = run["wall_seconds"] - run["decode_seconds"]
    for start in range(0, steps, quantum):
        end = min(start + quantum, steps)
        for group in ((0, 1), (2, 3)):
            if any(run["stage_spans"][i][3*start][1] < previous for i in group):
                raise ValueError("Decode wave crossed an emission barrier")
            previous = max(run["lanes"][2*i]["emissions"][end] for i in group)


def pipeline_summary(serial, panel, width, *, mean_demand=False):
    """Measure independent histories, including each request's worst emission gap."""
    if (width not in (4, 8) or serial.get("prompt_prefetch") != "previous-window-yield-v1"
            or serial.get("prefill_profile") != "native-nvfp4x4-f32-v1"
            or panel.get("generate", 0) < 2):
        raise ValueError("Expected wide staged Small decode")
    ref = dict(serial, prompt_prefetch="pair-next-layer-yield-v1")
    policy = "stage-local-sqrt7-match32"
    if mean_demand:
        if panel.get("tc_interleave") not in GROUP_ROWS:
            raise ValueError("Mean demand requires paired stage owners")
        policy += "-mean"
    summary = _stage_arm(ref, panel, True, True, policy, stage_refill=True, width=width)
    if any("decode_wave_steps" in r for r in panel["runs"]):
        quantum = panel["runs"][0].get("decode_wave_steps")
        if (width != 8 or panel.get("tc_interleave") != "stage-pairs" or type(quantum) is not int
                or not 1 <= quantum < panel["generate"]):
            raise ValueError("Invalid decode wave configuration")
        for run in panel["runs"]:
            check_waves(run, quantum, panel["generate"] - 1)
        summary["decode_wave_steps"] = quantum
        summary["first_gap_ms"] = [1000 * (b - a) for a, b in zip(
            summary["ttft"], summary["second_token"], strict=True)]
    summary["cache_trial"] = policy
    policies = {r.get("stage_admission", "mutex") for r in panel["runs"]}
    if len(policies) != 1 or not policies <= {"mutex", "fifo"}:
        raise ValueError("Inconsistent admission policy")
    summary["admission"] = policies.pop()
    warm = panel["runs"][1:]
    rows = GROUP_ROWS.get(panel["tc_interleave"], 1)
    summary["rows_per_worker"] = rows
    if rows > 1:
        summary["shared_expert_tiles"] = sum(r["shared_picks"] for r in warm)
        summary["expert_selections"] = 2 * 48 * 8 * sum(r["paired_steps"] for r in warm)
    summary["ownership"] = [stage_ownership(r, width, rows=rows) for r in warm]
    summary["max_gap_ms"] = []
    summary["max_progress_skew"] = []
    for run in warm:
        events = []
        for lane, record in enumerate(run["lanes"]):
            times = record["emissions"]
            summary["max_gap_ms"].append(1000 * max(b - a for a, b in zip(times, times[1:])))
            events.extend((t, lane) for t in times[1:])
        # All first tokens are ready at decode start. Count the largest
        # lead over the slowest history at any subsequent emission time.
        progress = [0] * width
        skew = 0
        events.sort()
        for i, (t, lane) in enumerate(events):
            progress[lane] += 1
            if i + 1 == len(events) or t != events[i+1][0]:
                skew = max(skew, max(progress) - min(progress))
        summary["max_progress_skew"].append(skew)

    transitions = len(warm) * width * (panel["generate"] - 1)
    summary["upload_mib_per_transition_by_gpu"] = [
        sum(r["decode_expert_tiers"][g]["expert_upload_bytes"] for r in warm) / transitions / 2**20
        for g in range(2)]
    return summary


def stage_refill_comparison(serial, control, candidate, *, slots=False):
    """Vary copy teams or slot matching, never both, on two local stages."""
    if (serial.get("prompt_prefetch") != "previous-window-yield-v1"
            or serial.get("prefill_profile") != "native-nvfp4x4-f32-v1"
            or ("decode_stage" in control) != slots
            or (slots and control["decode_stage"] != candidate.get("decode_stage"))):
        raise ValueError("Expected matched Small serial and stage controls")
    ref = dict(serial, prompt_prefetch="pair-next-layer-yield-v1")
    result = {}
    for name, panel in (("control", control), ("matched" if slots else "staged", candidate)):
        policy = "stage-local-sqrt7-match32" if name == "matched" else "stage-local-sqrt7"
        summary = _stage_arm(ref, panel, True, True, policy, stage_refill=slots or name == "staged")
        summary["ownership"] = [check_local_stages(panel, r) for r in panel["runs"]][1:]
        summary["fresh_slots"] = [sum(r["decode_expert_tiers"][g]["misses"]
                                      - r["decode_expert_tiers"][g]["reused_slots"]
                                      for r in panel["runs"][1:]) for g in (0, 1)]
        result[name] = summary
    return result


def retention_comparison(serial, lru, frequency):
    """Compare cache policy with identical arithmetic, prompt order and stage overlap."""
    lengths = list(map(len, serial["prompts"]))
    if (serial.get("prefill_profile") != "native-nvfp4x4-f32-v1"
            or serial.get("prompt_prefetch") != "previous-window-yield-v1"
            or serial.get("prefill_width") != 8192 or serial.get("expert_window_rows") != 8192
            or serial.get("generate") != 128 or not serial.get("prompt_turnover")
            or len(lengths) not in (6, 14) or lengths != [8192, 8191] + [8192] * (len(lengths) - 2)):
        raise ValueError("Expected NVFP4x4 serial turnover reference")
    ref = dict(serial, prompt_prefetch="pair-next-layer-yield-v1")
    result = {}
    for name, panel, tag in (("lru", lru, None), ("frequency", frequency, "stage-local-sqrt7")):
        summary = _stage_arm(ref, panel, True, True, tag)
        summary["ownership"] = [stage_ownership(r) for r in panel["runs"]][1:]
        summary["pairs"] = [dict(decode_s=r["decode_seconds"], wall_s=r["wall_seconds"],
                                 upload_bytes=sum(t["expert_upload_bytes"] for t in r["decode_expert_tiers"]))
                            for r in panel["runs"][1:]]
        result[name] = summary
    return result


def stage_comparison(serial, sequential, alternating):
    """Check all four combinations of prompt order and stage overlap."""
    # The historical oracle reserved 16K rows and used the V2 decoder.
    # Also accept an identical 8K V3 build. Never mix the other settings.
    layout = (serial.get("decode_attention"), serial.get("expert_window_rows"))
    if (layout not in (("contiguous-query-tile-v2", 16384), ("contiguous-query-tile-v3", 8192))
            or serial.get("prefill_width") != 8192
            or serial.get("prompt_prefetch") != "previous-window-yield-v1"
            or not serial.get("prompt_turnover") or serial.get("generate") != 128
            or list(map(len, serial["prompts"])) != [8192, 8191] + [8192] * 4):
        raise ValueError("Expected serial 8K turnover reference")
    timed = any("stage_spans" in r for panel in (*sequential, *alternating) for r in panel["runs"])
    result = {}
    for prefix, arms in (("sequential", sequential), ("alternating", alternating)):
        prefetch = serial["prompt_prefetch"] if prefix == "sequential" else "pair-next-layer-yield-v1"
        ref = dict(serial, decode_attention="contiguous-query-tile-v3", expert_window_rows=8192,
                   prompt_prefetch=prefetch)
        for policy, panel in zip(("control", "candidate"), arms, strict=True):
            summary = _stage_arm(ref, panel, prefix == "alternating", policy == "candidate")
            if timed:
                if any(("stage_spans" in r) != (policy == "candidate") for r in panel["runs"]):
                    raise ValueError("Incomplete ownership evidence")
                if policy == "candidate":
                    summary["ownership"] = [stage_ownership(r) for r in panel["runs"]][1:]
            result[prefix + "_" + policy] = summary
    return result


def warm_rates(panel):
    """Exclude the first pair. Include the other prefill in lane zero's first gap."""
    if "diagnostic" in panel or any("oracle_ns" in row for row in panel["runs"]):
        raise ValueError("Resident replay uses future expert selections")
    if any(r.get("continuation_trace") for r in panel["runs"]):
        raise ValueError("Continuation traces include diagnostic overhead")
    interleaved = "tc_interleave" in panel
    groups = panel["runs"][1 if interleaved else 2:]
    if interleaved:
        rows = [lane for group in groups for lane in group["lanes"]]
        gaps = [b - a for lane in rows for a, b in zip(lane["emissions"], lane["emissions"][1:])]
        seconds = sum(group["decode_seconds"] for group in groups)
        wall = sum(group["wall_seconds"] for group in groups)
    else:
        rows = groups
        gaps = [delay for row in rows for delay in row["decode_seconds"]]
        seconds = sum(gaps)
        wall = seconds + sum(row["prefill_seconds"] for row in rows)
    if not gaps:
        raise ValueError("No warm decode transitions")
    gaps.sort()
    prompts = panel["prompts"]
    skip = len(panel["runs"][0]["lanes"]) if interleaved else 2
    inputs = sum(len(prompts[i % len(prompts)]) for i in range(skip, skip + len(rows)))
    uploaded = sum(t["expert_upload_bytes"] for g in groups for t in g["decode_expert_tiers"])
    storage = {}
    phases = ("prefill_ram", "decode_ram")
    if any(key in g for g in groups for key in phases):
        if any(key not in g for g in groups for key in phases):
            raise ValueError("Incomplete paired RAM snapshots")
        for key in phases:
            values = [g[key]["process_storage_read_bytes"] for g in groups]
            if any(n is not None and (type(n) is not int or n < 0) for n in values):
                raise ValueError("Invalid process storage byte delta")
            storage[key.split("_")[0]] = None if None in values else sum(values)
    energy = {}
    if any("decode_board_mj" in g or "prefill_board_mj" in g for g in groups):
        for phase, tokens in (("prefill", inputs), ("decode", len(gaps))):
            readings = [g.get(phase + "_board_mj") for g in groups]
            if any(not isinstance(v, list) or len(v) != 2 or any(type(n) is not int or n <= 0 for n in v)
                   for v in readings):
                raise ValueError("Invalid board energy evidence")
            energy[phase + "_gpu_j_per_token"] = sum(map(sum, readings)) / (1000 * tokens)
    return dict(**energy, prefill_tps=inputs / sum(row["prefill_seconds"] for row in rows),
                decode_tps=len(gaps) / seconds, output_tps=(len(rows) + len(gaps)) / wall,
                decode_upload_mib_per_transition=uploaded / len(gaps) / 2**20,
                process_storage_read_bytes=storage or None,
                itl_ms=[1000 * gaps[ceil(q * len(gaps)) - 1] for q in (.5, .95, .99, 1)])


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--peer", action="store_true", help="Compare remote expert hits against local serial")
    parser.add_argument("--window8k", action="store_true",
                        help="Check a striped 8K build against a 16K control on single-window prompts")
    parser.add_argument("--prefetch-control", type=Path, help="Matched 8K alternating-layer control")
    parser.add_argument("--sequential-control", type=Path,
                        help="Also compare sequential admission using the same 8K serial oracle")
    parser.add_argument("--stage-controls", type=Path, nargs=3,
                        metavar=("SEQUENTIAL", "OVERLAP", "ALTERNATING"),
                        help="Check combined trial against the other three schedule combinations")
    parser.add_argument("--retention-control", type=Path, help="Matched LRU control for stage-local frequency")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--stage-refill-control", type=Path, help="Matched scalar overlap without copy teams")
    stage.add_argument("--stage-slot-control", type=Path, help="Matched staged overlap without slot matching")
    stage.add_argument("--pipeline-width", type=int, choices=(4, 8),
                       help="Validate independent scalar histories with a matched serial panel")
    parser.add_argument("--mean-demand", action="store_true",
                        help="Require the grouped pipeline trial seeded by mean prompt demand")
    args = parser.parse_args()
    if args.mean_demand and not args.pipeline_width:
        parser.error("--mean-demand requires --pipeline-width")
    control = json.loads(args.serial.read_text())
    panel = json.loads(args.trial.read_text())
    if args.stage_refill_control or args.stage_slot_control or args.pipeline_width:
        if any((args.peer, args.window8k, args.prefetch_control, args.sequential_control,
                args.stage_controls, args.retention_control)):
            parser.error("Stage comparison requires only the serial, control and candidate panels")
        if args.pipeline_width:
            print(json.dumps(pipeline_summary(control, panel, args.pipeline_width, mean_demand=args.mean_demand), allow_nan=False))
            raise SystemExit
        before = json.loads((args.stage_refill_control or args.stage_slot_control).read_text())
        result = stage_refill_comparison(control, before, panel, slots=bool(args.stage_slot_control))
        print(json.dumps(result, allow_nan=False))
        raise SystemExit
    if args.retention_control:
        if args.peer or args.window8k or args.prefetch_control or args.sequential_control or args.stage_controls:
            parser.error("Retention comparison requires only the serial oracle, LRU and frequency")
        lru = json.loads(args.retention_control.read_text())
        print(json.dumps(retention_comparison(control, lru, panel), allow_nan=False))
        raise SystemExit
    if args.sequential_control and not args.prefetch_control:
        parser.error("--sequential-control requires --prefetch-control")
    if args.stage_controls:
        if args.peer or args.window8k or args.prefetch_control:
            parser.error("Stage comparison requires only the serial oracle and four scalar arms")
        first, second, third = [json.loads(p.read_text()) for p in args.stage_controls]
        print(json.dumps(stage_comparison(control, (first, second), (third, panel)), allow_nan=False))
        raise SystemExit
    if args.prefetch_control:
        if args.peer or args.window8k:
            parser.error("The prefetch comparison already selects the striped 8K fixture")
        baseline = json.loads(args.prefetch_control.read_text())
        sequential = json.loads(args.sequential_control.read_text()) if args.sequential_control else None
        print(json.dumps(prefetch_comparison(control, baseline, panel, sequential=sequential), allow_nan=False))
        raise SystemExit
    qualify(control, panel, peer=args.peer, window8k=args.window8k)
    print(f'{len(panel["runs"])} pairs matched independent tokens, logits and TC dispatch')
    if not any(r.get("continuation_trace") for data in (control, panel) for r in data["runs"]):
        print(json.dumps(dict(serial=warm_rates(control), trial=warm_rates(panel)), allow_nan=False))
