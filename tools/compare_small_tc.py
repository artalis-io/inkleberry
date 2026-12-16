#!/usr/bin/env python3
"""Compare fresh, single-prompt Small profiles without relaxing the exact qualification gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from inkling2_small_reference import EXPERTS, HIDDEN, TOP_K, VOCAB


def capture(directory, data, n, index):
    runs = data["runs"]
    if len(runs) < 2:
        raise ValueError("Missing repeated capture")
    first = None
    for i in range(index, len(runs), len(data["prompts"])):
        run = runs[i]
        raw = (directory / f"logits-{i}.f32").read_bytes()
        routes = (directory / f"prompt-{i}.jsonl").read_bytes()
        key = (hashlib.sha256(raw).hexdigest(), hashlib.sha256(routes).hexdigest(), run["tokens"])
        if (not run["prompt_trace"] or key[0] != run["logits_sha256"]
                or (first is not None and key != first)):
            raise ValueError("Logits, route packets or prediction drifted between repeats")
        first = key
    logits = struct.unpack(f"<{VOCAB}f", raw)
    if not all(map(math.isfinite, logits)) or [max(range(VOCAB), key=logits.__getitem__)] != first[2]:
        raise ValueError("Invalid prediction")
    layers = [[] for _ in range(48)]
    for line in routes.splitlines():
        layer, picks = json.loads(line)
        if not 0 <= layer < 48 or not picks or len(picks) % TOP_K:
            raise ValueError("Malformed route packet")
        for j in range(0, len(picks), TOP_K):
            ids = picks[j:j+TOP_K]
            if ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= EXPERTS:
                raise ValueError("Invalid expert IDs")
            layers[layer].append(set(ids))
    if any(len(layer) != n for layer in layers):
        raise ValueError("Incomplete route trace")
    return logits, layers


def compare_launches(reference, candidate, *, native_wide=False):
    """Same profile and window, one launch policy change at a time."""
    baseline = None
    for trial, directory in enumerate((reference, candidate)):
        data = json.loads((directory / "generation.json").read_text())
        if native_wide:
            plan = "lt-e2m1x4-128-1024col-cut128-nosplit-v1" if trial else "lt-e2m1x4-128col-nosplit-v1"
            if (data.get("prefill_profile") != "native-nvfp4x4-f32-v1"
                    or data.pop("expert_gemm", None) != dict(profile=plan, tile_rows=5504)):
                raise ValueError("Unexpected native plan or scratch limit")
        if (native_wide or trial) and data.pop("flash_group", None) != 512:
            raise ValueError("Missing 512-row attention group")
        if ("flash_group" in data or data.get("attention_tile") != 512
                or data.get("attention_profile") != "maya-flash-f16-f32kv-v1"
                or data.get("expert_window_rows") != 22016 or len(data["prompts"]) != 1
                or data.get("generate") != 1 or data.get("cache", {}).get("no_peer_access") is not True):
            raise ValueError("Expected single-pass flash capture")
        n = len(data["prompts"][0])
        if not 16384 < n <= 22016:
            raise ValueError("Expected long single-pass prompt")
        capture(directory, data, n, 0)
        runs = data.pop("runs")
        picks = runs[0]["tc_picks"]
        if (len(picks) != 2 or sum(picks) != n * TOP_K * 48
                or any(run["tc_picks"] != picks for run in runs)):
            raise ValueError("Inconsistent device counts")
        # capture checked every repeat including the complete route packets.
        routes = hashlib.sha256((directory / "prompt-0.jsonl").read_bytes()).hexdigest()
        observed = data, len(runs), picks, runs[0]["logits_sha256"], routes
        if baseline is not None and observed != baseline:
            raise ValueError("Flash configuration, routes or logits differ")
        baseline = observed
    return dict(tokens=n, repeats=len(runs), selections=sum(picks),
                logits_sha256=runs[0]["logits_sha256"], routes_sha256=routes)


def compare_direct(reference, candidate):
    """Check a changing prompt suite with fixed 128-row direct products."""
    controls = []
    for path, tile, chunk in ((reference, 128, None), (candidate, 512, 128)):
        data = json.loads((path / "generation.json").read_text())
        prompts = data["prompts"]
        if (data.pop("attention_tile") != tile or data.pop("dense_chunk", None) != chunk
                or data.get("dense_profile") != "bf16-rn-direct-f32-v1"
                or data.get("prompt_turnover") is not True or data["generate"] != 1
                or len(data["runs"]) != len(prompts) or len(prompts) < 2
                or len(set(map(tuple, prompts))) != len(prompts)):
            raise ValueError("Expected distinct direct prompts with 128 and split 512 tiles")
        controls.append(data)
    left, right = controls
    if {k: v for k, v in left.items() if k != "runs"} != {k: v for k, v in right.items() if k != "runs"}:
        raise ValueError("Direct prompt inputs or configuration differ")
    total = 0
    for i, prompt in enumerate(left["prompts"]):
        n = len(prompt)
        if n < 512:
            raise ValueError("Direct capture must exercise a full attention tile")
        # Same expert windows, so require even packet boundaries to match.
        capture(reference, left, n, i)
        for name in (f"logits-{i}.f32", f"prompt-{i}.jsonl"):
            if (reference / name).read_bytes() != (candidate / name).read_bytes():
                raise ValueError(f"Direct capture differs in {name}")
        a, b = left["runs"][i], right["runs"][i]
        picks = a["tc_picks"]
        if (b.get("prompt_trace") is not True or len(picks) != 2 or min(picks) < 0
                or sum(picks) != n * TOP_K * 48
                or any(a[k] != b[k] for k in ("tc_picks", "tokens", "logits_sha256"))):
            raise ValueError("Direct prediction or dispatch differs")
        total += sum(picks)
    return dict(prompts=len(left["prompts"]), selections=total)


def compare_windows(reference, candidate, *, index=0, prompts=1, single_pass=False, native=False):
    """Require identical routes and binary logits despite different packet boundaries."""
    baseline = None
    groups = {}
    if native and not single_pass:
        raise ValueError("Native window comparison requires single-pass mode")
    widths = (16384, 22016) if single_pass else (8192, 16384)
    for directory, width in zip((reference, candidate), widths, strict=True):
        data = json.loads((directory / "generation.json").read_text())
        direct = data.get("mx_profile") == "mxfp8-shift12-f16-f32-v1"
        if single_pass and (not direct or data.get("cache", {}).get("no_peer_access") is not True):
            raise ValueError("Expected unmapped direct expert execution")
        if direct:
            control = dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2)
            profile = "native-nvfp4x4-f32-v1" if native else "maya-nvfp4-f16-f32-v1"
            if (data.get("prefill_profile") != profile
                    or data.get("expert_placement") != "prompt-even-odd-parallel"
                    or data.get("mx_gemm" if native else "expert_gemm") != control):
                raise ValueError("Unexpected direct expert configuration")
            if native:
                # The four components share the window's FP32 scratch.
                plan = dict(profile="lt-e2m1x4-128col-nosplit-v1", tile_rows=width // 4)
                if data.pop("expert_gemm", None) != plan:
                    raise ValueError("Unexpected native tile or GEMM plan")
        if (data.pop("expert_window_rows") != width or data["generate"] != 1
                or len(data["prompts"]) != prompts or data.get("frame_mode") != "device_rows"
                or (not direct and data.get("mx_profile") != "mxfp8-shift12-residual-f32-v1")):
            raise ValueError(f"Expected {width}-row device window")
        if len(data["runs"]) < 2 * prompts or len(data["runs"]) % prompts:
            raise ValueError("Incomplete window repeats")
        n = len(data["prompts"][index])
        if n <= widths[0] or (single_pass and n > widths[1]):
            raise ValueError("Prompt must cross the original window and fit the candidate in single-pass mode")
        _, routes = capture(directory, data, n, index)
        # Count distinct experts per layer and dispatch, including the
        # driver's split that avoids a final single-row dispatch.
        totals = dict(nvfp4=0, mxfp8=0)
        for layer, picks in enumerate(routes):
            offset = 0
            while offset < n:
                end = min(n, offset + width - (n - offset == width + 1))
                totals["nvfp4" if layer < 40 else "mxfp8"] += len(set().union(*picks[offset:end]))
                offset = end
        groups[width] = totals
        runs = data.pop("runs")[index::prompts]
        for run in runs:
            counts = [t["prompt_windows"] for t in run["prefill_expert_tiers"]]
            if (counts != [24 * math.ceil(n / width)] * 2 or len(run["tc_picks"]) != 2
                    or sum(run["tc_picks"]) != n * TOP_K * 48 or run["tc_picks"] != runs[0]["tc_picks"]):
                raise ValueError("Incomplete expert window dispatch")
        observed = data, len(runs), runs[0]["tc_picks"], runs[0]["logits_sha256"], routes
        if baseline is not None and observed != baseline:
            raise ValueError("Window configuration, logits or selections differ")
        baseline = observed
    return dict(tokens=n, repeats=len(runs), selections=n * TOP_K * 48,
                logits_sha256=runs[0]["logits_sha256"], expert_groups=groups)


def scan_traffic(runs):
    """Distinguish pinned backing, explicit staging and ordinary pageable uploads."""
    totals = [0, 0]
    traffic = []
    for run in runs:
        tiers = run["prefill_expert_tiers"]
        if [t["gpu"] for t in tiers] != [0, 1]:
            raise ValueError("Expected both scan uploaders")
        # One prediction means there are no decode transfers.
        if tiers != run["expert_tiers"]:
            raise ValueError("Scan traffic differs from total uploads")
        row = []
        for t in tiers:
            uploaded, pinned, staged = (t[k] for k in (
                "expert_upload_bytes", "pinned_upload_bytes", "staged_upload_bytes"))
            if (any(type(x) is not int or x < 0 for x in (uploaded, pinned, staged))
                    or pinned + staged > uploaded):
                raise ValueError("Inconsistent scan transfer counters")
            totals[t["gpu"]] += staged
            row.append((pinned, staged, uploaded - pinned - staged))
        traffic.append(row)
    if not all(totals):
        raise ValueError("No staged copies observed on one or both GPUs")
    return traffic


def check_panel(reference, candidate):
    """Match untraced timing to a repeated, fully captured four-prompt panel."""
    from benchmark_small_campaign import summarize
    data = json.loads((reference / "generation.json").read_text())
    path = candidate / "generation.json"
    timing = json.loads(path.read_text())
    samples = summarize(path)["runs"]
    runs = timing.pop("runs")
    prompts = data["prompts"]
    if (len(prompts) != 4 or len(set(map(tuple, prompts))) != 4 or data["generate"] != 1
            or len(data["runs"]) != 8 or len(runs) != 8
            or timing != {k: v for k, v in data.items() if k != "runs"}):
        raise ValueError("Expected matching repeated four-prompt configurations")
    for index, prompt in enumerate(prompts):
        capture(reference, data, len(prompt), index)
    for run, ref in zip(runs, data["runs"], strict=True):
        if run.get("prompt_trace") or run.get("prompt_swap_bytes") != [0, 0]:
            raise ValueError("Trace or swap in panel timing")
        if any(run[k] != ref[k] for k in ("tokens", "tc_picks", "logits_sha256")):
            raise ValueError("Timed panel differs from capture")

    traffic = None
    if "scan_stage_mib" in data:
        if (data["scan_stage_mib"] != 128 or data["expert_pinned_mib"] <= 128
                or data["expert_placement"] != "prompt-even-odd-parallel"):
            raise ValueError("Unexpected staged scan configuration")
        scan_traffic(data["runs"])
        traffic = scan_traffic(runs)

    def phase(start, stop):
        part = samples[start:stop]
        result = dict(prefill=sum(len(prompts[i % 4]) for i in range(start, stop)) / sum(x["wall"] for x in part),
                      slowest=max(x["wall"] for x in part), storage=sum(x["storage"] for x in part),
                      upload=sum(x["upload"] for x in part))
        if traffic is not None:
            for j, name in enumerate(("pinned", "staged", "pageable")):
                result[name] = [sum(row[gpu][j] for row in traffic[start:stop]) for gpu in (0, 1)]
        return result

    return dict(first=phase(0, 1), unseen=phase(1, 4), revisited=phase(4, 8), warm=phase(1, 8))


def prefix_diagnosis(directory):
    data = json.loads((directory / "generation.json").read_text())
    prompts = data["prompts"]
    if (len(prompts) != 2 or len(data["runs"]) != 4 or data["generate"] != 1
            or any(len(p) != 2048 for p in prompts)
            or prompts[0][:2019] != prompts[1][:2019] or prompts[0][2019:] == prompts[1][2019:]):
        raise ValueError("Expected two 2048-token prompts with a changed 29-token suffix")
    _, a = capture(directory, data, 2048, 0)
    _, b = capture(directory, data, 2048, 1)
    first = None
    changed = [0, 0]
    for layer, (left, right) in enumerate(zip(a, b, strict=True)):
        for position, (u, v) in enumerate(zip(left, right, strict=True)):
            if u != v:
                changed[int(position >= 2019)] += len(u - v)
                if first is None and position < 2019:
                    first = dict(layer=layer, position=position)
    if not changed[1]:
        raise ValueError("Perturbation did not change suffix routes")
    return dict(prefix_changes=changed[0], suffix_changes=changed[1], first_prefix_change=first)


def route_diagnosis(directories, first, selections, runs):
    """Report the FP64 replay even when it disagrees with device top-k."""
    layer, position = first["layer"], first["position"]
    samples = []
    summary = []
    for directory, expected in zip(directories, selections, strict=True):
        files = [directory / f"router-{i}-{layer}-{position}.json" for i in runs]
        if not any(path.exists() for path in files):
            continue
        raw = files[0].read_bytes()
        if any(path.read_bytes() != raw for path in files[1:]):
            raise ValueError("Non-repeatable router capture")
        record = json.loads(raw)
        rank, x = record["rank"], record["inputs"]
        if (record["layer"] != layer or record["position"] != position
                or record["ids"] != sorted(expected) or len(rank) != EXPERTS or len(x) != HIDDEN
                or not all(map(math.isfinite, rank + x))):
            raise ValueError("Inconsistent router probe")
        order = sorted(range(EXPERTS), key=rank.__getitem__, reverse=True)
        a, b = order[TOP_K-1:TOP_K+1]
        summary.append(dict(boundary=[a, b], margin=rank[a]-rank[b],
                            matches_device=set(order[:TOP_K]) == expected))
        samples.append(x)
    if not samples:
        return None
    if len(samples) != 2:
        raise ValueError("Missing paired router probe")
    delta = [a-b for a, b in zip(*samples, strict=True)]
    return dict(fp64=summary, input_max_abs=max(map(abs, delta)),
                input_rms=math.sqrt(math.fsum(v*v for v in delta)/len(delta)))


def compare(reference, candidate, index=0):
    a, b = [json.loads((d / "generation.json").read_text()) for d in (reference, candidate)]
    dense = b.pop("dense_profile", None)
    profile = b.pop("prefill_profile", None)
    split_trial = dense == "bf16x3-k8-f32-v1"
    direct = dense == "bf16-rn-direct-f32-v1"
    single = profile == "maya-nvfp4-f16-f32-v1" and dense is not None
    mx = b.pop("mx_profile", None)
    reduction = b.pop("expert_reduction", None)
    combined = direct and single and reduction == "stripe-f32-v1"
    if reduction is not None and (reduction != "stripe-f32-v1" or not (combined or (split_trial and not single))
                                  or "expert_reduction" in a):
        raise ValueError("Expected rank-ordered control for striped reduction")
    all_layers = single or direct or reduction is not None
    control = "maya-nvfp4-residual-f32-v1" if single else profile
    if all_layers and (not (split_trial or direct) or (single and direct and not combined)
                       or a.pop("mx_profile", None) != "mxfp8-shift12-residual-f32-v1"
                       or not mx or not b.get("expert_gemm")):
        raise ValueError("Expected matched all-layer residual control")
    if dense is not None and (not (split_trial or direct or dense == "bf16x3-k32-f32-v1")
                              or control != "maya-nvfp4-residual-f32-v1"):
        raise ValueError("Unexpected dense profile")
    flash = b.pop("attention_profile", None)
    if split_trial or b.get("expert_window_rows") == 8192 or (mx and b.get("expert_gemm")):
        plan = b.get("expert_gemm")
        algorithms = plan.get("algorithms") if isinstance(plan, dict) else None
        if (not dense or b.get("expert_placement") not in ("prompt-even-odd-parallel", "prompt-even-odd-serial")
                or not isinstance(algorithms, list) or len(algorithms) != 2 or algorithms[0] != algorithms[1]
                or not isinstance(algorithms[0], list) or len(algorithms[0]) != 2
                or any(type(i) is not int or i < 0 for pair in algorithms for i in pair)
                or plan.get("profile") != "lt-128col-nosplit-v1"):
            raise ValueError("Expected striped fixed GEMM with matching algorithms on both GPUs")
    if mx is not None:
        expected_mx = "mxfp8-shift12-f16-f32-v1" if single else "mxfp8-shift12-residual-f32-v1"
        # For the combined trial require identical dense arithmetic so even
        # layer zero remains an exact sentinel before any expert runs.
        expected_dense = "bf16x3-k8-f32-v1" if direct and not combined else dense
        if (mx != expected_mx or not dense or a.pop("dense_profile", None) != expected_dense
                or a.get("prefill_profile") != control or not b.get("expert_window_rows")
                or a.pop("attention_profile", None) != flash):
            raise ValueError("Expected matched residual control for MXFP8 experiment")
        if flash is not None or b.get("expert_gemm") or split_trial:
            if (flash != "maya-flash-f16-f32kv-v1" or not b.get("expert_gemm")
                    or b.get("attention_tile") not in (64, 128, 512)):
                raise ValueError("Expected fixed GEMM and fused attention together for MXFP8")
    elif split_trial:
        if (flash != "maya-flash-f16-f32kv-v1" or a.pop("attention_profile", None) != flash
                or b.get("attention_tile") not in (64, 128, 512)
                or a.pop("dense_profile", None) != "bf16x3-k32-f32-v1"
                or a.get("prefill_profile") != control or not b.get("expert_window_rows")):
            raise ValueError("Expected matched 32-part control for dense split experiment")
    elif flash is not None:
        if (flash != "maya-flash-f16-f32kv-v1" or not dense
                or a.pop("dense_profile", None) != dense or a.get("prefill_profile") != control
                or not b.get("expert_window_rows") or b.get("attention_tile") not in (64, 128, 512)):
            raise ValueError("Expected matched dense control for flash experiment")
    if dense and a.get("prefill_profile") == control:
        if a.get("expert_window_rows") != b.get("expert_window_rows"):
            raise ValueError("Mismatched dense experiment windows")
        a.pop("prefill_profile")
        a.pop("expert_window_rows", None)
    if a.get("dense_profile"):
        raise ValueError("Expected control with original dense projections")
    window = b.pop("expert_window_rows", None)
    if window is not None and window not in (128, 1024, 2048, 4096, 8192):
        raise ValueError("Unknown TC expert window")
    if (profile not in ("maya-nvfp4-f16-f32-v1", "maya-nvfp4-residual-f32-v1") or a.get("prefill_profile")
            or a["generate"] != 1 or not 0 <= index < len(a["prompts"])
            or {k: v for k, v in a.items() if k != "runs"} != {k: v for k, v in b.items() if k != "runs"}):
        raise ValueError("Expected matched exact and TC prefill captures")
    n = len(a["prompts"][index])
    if (n < 2 or len(a["runs"]) != len(b["runs"]) or len(a["runs"]) < 2 * len(a["prompts"])
            or len(a["runs"]) % len(a["prompts"])):
        raise ValueError("Mismatched or empty capture")
    for i in range(index, len(a["runs"]), len(a["prompts"])):
        left, right = a["runs"][i], b["runs"][i]
        if mx:
            for run, layers in ((left, 48 if all_layers else 40), (right, 48)):
                counts = run.get("tc_picks", [])
                if (len(counts) != 2 or any(type(c) is not int or c < 0 for c in counts)
                        or sum(counts) != n * TOP_K * layers):
                    raise ValueError("Incomplete MXFP8 comparison dispatch")
        if "prefill_expert_tiers" in left or "prefill_expert_tiers" in right:
            counts = [[t["prompt_windows"] for t in run["prefill_expert_tiers"]] for run in (left, right)]
            if counts[0] != counts[1] or not sum(counts[0]):
                raise ValueError("Expert window counts differ")
    x, ref = capture(reference, a, n, index)
    y, tc = capture(candidate, b, n, index)
    missing = [0] * len(ref)
    by_position = [0] * ((n + 1023) // 1024)
    first = None
    for layer, (left, right) in enumerate(zip(ref, tc, strict=True)):
        for position, (u, v) in enumerate(zip(left, right, strict=True)):
            if u == v:
                continue
            lost = u - v
            if first is None:
                first = dict(layer=layer, position=position, removed=sorted(lost), added=sorted(v-u))
            missing[layer] += len(lost)
            by_position[position // 1024] += len(lost)
    diagnosis = {}
    if flash:
        diagnosis["attention_profile"] = flash
    if reduction:
        diagnosis["expert_reduction"] = reduction
    if (single or reduction) and first and first["layer"] == 0:
        raise ValueError("Route changed before first expert output")
    if mx and not all_layers and first and first["layer"] <= 40:
        raise ValueError("Route changed before first MXFP8 expert output")
    if mx:
        diagnosis["mx_profile"] = mx
    if first:
        selections = [rows[first["layer"]][first["position"]] for rows in (ref, tc)]
        runs = range(index, len(a["runs"]), len(a["prompts"]))
        replay = route_diagnosis((reference, candidate), first, selections, runs)
        if replay:
            diagnosis["router_probe"] = replay
    return dict(**diagnosis, profile=profile, dense_profile=dense, expert_window_rows=window, tokens=n,
                first_changed_route=first, changed_picks_per_1024=by_position,
                changed_picks_by_layer=missing, overlap=1-sum(missing)/(48*n*TOP_K),
                **logit_metrics(x, y))


def logit_metrics(x, y):
    top = [sorted(range(VOCAB), key=v.__getitem__, reverse=True)[:5] for v in (x, y)]
    def log_sum_exp(values):
        peak = max(values)
        return peak + math.log(math.fsum(math.exp(z - peak) for z in values))

    lx, ly = log_sum_exp(x), log_sum_exp(y)
    kl = math.fsum(math.exp(i-lx) * ((i-lx)-(j-ly)) for i, j in zip(x, y, strict=True))
    tv = 0.5 * math.fsum(abs(math.exp(i-lx) - math.exp(j-ly)) for i, j in zip(x, y, strict=True))
    return dict(top5=top, kl_ref_tc=kl, total_variation=tv, max_abs=max(abs(i-j) for i, j in zip(x, y)))


def native_drift(reference, candidate):
    """Report native FP4x4 drift with every other prefill axis held fixed."""
    a, b = [json.loads((d / "generation.json").read_text()) for d in (reference, candidate)]
    control = dict(profile="lt-128col-nosplit-v1", algorithms=[[67, 67]] * 2)
    if (a.pop("prefill_profile", None) != "maya-nvfp4-f16-f32-v1"
            or b.pop("prefill_profile", None) != "native-nvfp4x4-f32-v1"
            or a.pop("expert_gemm", None) != control or b.pop("mx_gemm", None) != control
            or b.pop("expert_gemm", None) != dict(profile="lt-e2m1x4-128col-nosplit-v1", tile_rows=4096)
            or a.get("mx_profile") != "mxfp8-shift12-f16-f32-v1"
            or a.get("expert_window_rows") != 16384 or a.get("generate") != 1
            or not all(a.get(k) for k in ("checkpoint", "revision", "sha256", "prompts"))
            or len(a["runs"]) != len(b["runs"]) or len(a["runs"]) % len(a["prompts"])
            or {k: v for k, v in a.items() if k != "runs"} != {k: v for k, v in b.items() if k != "runs"}):
        raise ValueError("Expected matched FP16 and native FP4x4 captures")
    result = []
    for i, prompt in enumerate(a["prompts"]):
        n = len(prompt)
        for data in (a, b):
            for run in data["runs"][i::len(a["prompts"])]:
                counts = run.get("tc_picks", [])
                if (len(counts) != 2 or any(type(c) is not int or c < 0 for c in counts)
                        or sum(counts) != n * TOP_K * 48):
                    raise ValueError("Incomplete native comparison dispatch")
        x, ref = capture(reference, a, n, i)
        y, tc = capture(candidate, b, n, i)
        lost = [sum(len(u - v) for u, v in zip(left, right, strict=True))
                for left, right in zip(ref, tc, strict=True)]
        if lost[0]:
            raise ValueError("Routing changed before the first native projection")
        result.append(dict(tokens=n, lost=sum(lost), lost_by_layer=lost,
                           selections=n * 48 * TOP_K, **logit_metrics(x, y)))
    return result


def oracle_drift(reference, candidate):
    """Report quality only. Allow different execution layouts for the same checkpoint and prompts."""
    a, b = [json.loads((d / "generation.json").read_text()) for d in (reference, candidate)]
    if (any(not a.get(k) or a[k] != b.get(k) for k in ("checkpoint", "revision", "sha256", "prompts"))
            or any(k in a for k in ("prefill_profile", "dense_profile", "attention_profile", "mx_profile"))
            or not b.get("prefill_profile")):
        raise ValueError("Expected FP32 and experimental captures with identical checkpoint and prompts")
    count = len(a["prompts"])
    for data in (a, b):
        if data["generate"] != 1 or len(data["runs"]) < 2 * count or len(data["runs"]) % count:
            raise ValueError("Expected complete repeated one-token captures")
    result = []
    for i, prompt in enumerate(a["prompts"]):
        n = len(prompt)
        if n < 2:
            raise ValueError("Expected multi-token prompt")
        x, ref = capture(reference, a, n, i)
        y, tc = capture(candidate, b, n, i)
        lost = sum(len(u - v) for left, right in zip(ref, tc, strict=True)
                   for u, v in zip(left, right, strict=True))
        result.append(dict(tokens=n, lost=lost, selections=n * 48 * TOP_K, **logit_metrics(x, y)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true", help="Report native FP4x4 vs FP16 prefill drift")
    mode.add_argument("--oracle", action="store_true", help="Report drift against archived FP32 prompts")
    mode.add_argument("--direct", action="store_true", help="Check direct 128 vs split 512 prompt traces")
    mode.add_argument("--native-wide", action="store_true", help="Check fixed vs adaptive native FP4x4 plans")
    mode.add_argument("--flash-group", action="store_true", help="Check 128 vs 512 grouped attention traces")
    mode.add_argument("--native-single-pass", action="store_true", help="Compare native NVFP4x4 16384 and 22016 windows")
    mode.add_argument("--single-pass", action="store_true", help="Compare 16384 and 22016 row expert windows")
    mode.add_argument("--windows", action="store_true", help="Require exact 8K and 16K window agreement")
    mode.add_argument("--timing", action="store_true", help="Verify and summarize a timing-only panel against capture")
    mode.add_argument("--window-panel", action="store_true", help="Compare all four long tc-panel prompts")
    mode.add_argument("--prefix", action="store_true", help="Check tc-prefix after changing the suffix")
    args = parser.parse_args()
    if args.prefix:
        if args.candidate:
            parser.error("--prefix accepts only one capture")
        result = prefix_diagnosis(args.reference)
        print(json.dumps(result, indent=2))
        raise SystemExit(int(result["prefix_changes"] != 0))
    if not args.candidate:
        parser.error("Expected reference and candidate captures")
    if args.native:
        print(json.dumps(native_drift(args.reference, args.candidate), indent=2))
        raise SystemExit(0)
    if args.oracle:
        print(json.dumps(oracle_drift(args.reference, args.candidate), indent=2))
        raise SystemExit(0)
    if args.timing:
        print(json.dumps(check_panel(args.reference, args.candidate)))
        raise SystemExit(0)
    if args.window_panel:
        print(json.dumps([compare_windows(args.reference, args.candidate, index=i, prompts=4)
                          for i in range(4)]))
        raise SystemExit(0)
    if args.flash_group or args.native_wide:
        print(json.dumps(compare_launches(args.reference, args.candidate, native_wide=args.native_wide)))
        raise SystemExit(0)
    if args.direct:
        print(json.dumps(compare_direct(args.reference, args.candidate)))
        raise SystemExit(0)
    if args.windows or args.single_pass or args.native_single_pass:
        print(json.dumps(compare_windows(args.reference, args.candidate,
                                        single_pass=args.single_pass or args.native_single_pass,
                                        native=args.native_single_pass)))
        raise SystemExit(0)
    prompts = json.loads((args.reference / "generation.json").read_text())["prompts"]
    if not prompts:
        parser.error("No prompt captures")
    print(json.dumps([compare(args.reference, args.candidate, i) for i in range(len(prompts))], indent=2))
