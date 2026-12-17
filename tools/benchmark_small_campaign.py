#!/usr/bin/env python3
"""Prepare pinned Small inputs or summarize completed native probe reports."""
import argparse
import hashlib
from itertools import accumulate
import json
import math
import random
from pathlib import Path
from statistics import median

from inkling2_small_blocks import resident_bytes
from inkling2_small_reference import PIN
from tokenize_small_routes import TOKENIZERS_VERSION

# Raw continuation prompts. Separate workload mixes by use, never tune on release.
DEV = {
    "c": "/* Record %d. Return the number of enabled flags without changing the array. */\n"
         "size_t count_%d(const unsigned *p, size_t n) { size_t t=0; while(n) t += p[--n]&1u; return t; }\n",
    "english": "At station %d the morning train carried %d parcels. The dispatcher counted the boxes twice, "
               "recorded a delay in the register and called the receiving depot before departure.\n",
    "typescript": "export const entry%d = (xs: readonly number[]) => xs.filter(x => x > %d).map(x => ({ id: x, valid: true }));\n",
    "json": '{"batch":%d,"quantity":%d,"state":"pending","priority":["review","dispatch"],"accepted":false}\n',
}
HELD = {
    "hungarian": "A(z) %d. napon a könyvtár %d kötetet adott kölcsön. Az olvasók reggel érkeztek, "
                 "a könyvtáros pedig zárás előtt ellenőrizte a visszahozott példányokat.\n",
    "math": "Problem %d. Find all positive integer solutions of x + 3y = %d and prove your count by induction.\n",
    "extraction": "Appendix %d. The copper shipment has reference CX-%d. It must arrive on Thursday and requires a signed receipt.\n",
    "legal": "Clause %d. Within %d working days of delivery, the buyer shall provide written notice identifying any defects.\n",
    "agent": 'Tool result %d: {"exit":0,"files":%d}. Review the test output, summarize the remaining risk and select the next call.\n',
}


def turnover_inputs(tokenizer):
    """Four independent raw continuations per cohort, with no shared prompt."""
    root = Path(__file__).resolve().parents[1]
    stems = ("adaptive", "batch", "bind", "forward", "layout", "prefix", "spec")
    scripts = ("amalgamate", "analyze_batch2_profile", "analyze_moe_profile", "analyze_spec_trace",
               "benchmark_phases", "benchmark_serving", "check_checkpoint")
    docs = ("embedding", "serving-contract", "formal-verification", "storage",
            "inference-abi", "serving-vision", "long-context-tools")
    cases = ("agent", "hungarian", "json", "legal", "math", "english", "extraction")
    seen = set()
    for i, (stem, script, doc, case) in enumerate(zip(stems, scripts, docs, cases, strict=True)):
        template = (DEV | HELD)[case]
        text = "".join(template % (n, n * 7 + 5) for n in range(731, 753))
        row = [(root / rel).read_text() for rel in
               (f"src/engine/engine_{stem}.c", f"tools/{script}.py", f"docs/{doc}.md")]
        row.append(text)
        for source in row[i%4:] + row[:i%4]:
            ids = tokenizer.encode(source, add_special_tokens=False).ids[:128]
            if len(ids) != 128 or tuple(ids) in seen:
                raise ValueError("Short or duplicated turnover prompt")
            seen.add(tuple(ids))
            yield ids


def affinity_holdout(tokenizer):
    """Fixed body excerpts, independent of the original header-heavy turnover panel."""
    root = Path(__file__).resolve().parents[1]
    sources = {
        "src/model/{}.c": "chat inkling safetensors stream tokenizer tokenizer_load vision_model",
        "cuda/{}.cu": "cuda_abi kernels_dspark kernels_gemv kernels_inkling kernels_prefill vision_block vision_fp32",
        "tools/{}.py": "check_audit_boundaries cohort_soak compare_numerics generate_cuda_abi "
                       "investigate_pi model_release qualify_context",
        "docs/{}.md": "build cohort-soak conversation-streaming serving-operations "
                      "provider-batching precision-tradeoff serving-lifecycle",
    }
    prompts = []
    for pattern, stems in sources.items():
        for stem in stems.split():
            text = (root / pattern.format(stem)).read_text()
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            start = len(ids) // 2
            row = ids[start:start+128]
            if len(row) != 128:
                raise ValueError(f"Short holdout input: {stem}")
            prompts.append(row)
    if len(set(map(tuple, prompts))) != 28:
        raise ValueError("Duplicate holdout input")
    random.Random(127).shuffle(prompts)
    return prompts


def corpus_inputs(tokenizer, length):
    """Fixed, non-repeating repository excerpts for retention qualification."""
    root = Path(__file__).resolve().parents[1]
    sources = {
        "c": ("src/model/{}.c", "weights_recipe tokenizer tokenizer_load stream inkling"),
        "docs": ("docs/{}.md", "serving-contract serving-operations inference-abi serving-vision release-readiness"),
        "python": ("tools/{}.py", "qualify_mixed_http qualify_cohort_http qualify_http fixed_cohort_soak"),
        "cuda": ("cuda/{}.cu", "kernels_prefill kernels_dspark"),
    }
    prompts = {}
    for name, (pattern, stems) in sources.items():
        text = "\n\n".join((root / pattern.format(stem)).read_text(encoding="utf-8") for stem in stems.split())
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:length]
        if len(ids) != length or ids in prompts.values():
            raise ValueError(f"Short or duplicate corpus prompt: {name}")
        prompts[name] = ids
    return prompts


def prepare(model, out, suite, length):
    from tokenizers import Tokenizer, __version__
    path = model / "tokenizer.json"
    if __version__ != TOKENIZERS_VERSION or hashlib.sha256(path.read_bytes()).hexdigest() != PIN["sha256"]["tokenizer.json"]:
        raise ValueError("Use the pinned tokenizer and version")
    tokenizer = Tokenizer.from_file(str(path))
    if suite == "corpus":
        prompts = corpus_inputs(tokenizer, length)
        out.mkdir()
        for name, ids in prompts.items():
            (out / name).write_text(" ".join(map(str, ids)) + "\n")
        return
    if suite in ("turnover", "affinity-holdout"):
        if length != 128:
            raise ValueError("Turnover uses 128 positions")
        prompts = affinity_holdout(tokenizer) if suite == "affinity-holdout" else list(turnover_inputs(tokenizer))
        out.mkdir()
        (out / "panel").write_text("".join(" ".join(map(str, ids)) + "\n" for ids in prompts))
        return
    out.mkdir()
    for name, template in (DEV if suite == "dev" else HELD).items():
        text = "".join(template % (i, i * 7 + 5) for i in range(1, length // 12 + 5))
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:length]
        if len(ids) != length:
            raise ValueError("Short input")
        (out / name).write_text(" ".join(map(str, ids)) + "\n")


def stats(values, *, signed=False):
    xs = sorted(values)
    if not xs or not all(math.isfinite(x) and (signed or x >= 0) for x in xs):
        raise ValueError("Invalid sample")
    return [median(xs), xs[0], xs[-1]]


def prompt_uploads(row):
    """Count complete expert loads independently of when demand interrupts prefetch."""
    predicted = row["prefetch"]
    tiers = row["prefill_expert_tiers"]
    if not tiers or any(type(t[k]) is not int or t[k] < 0 for t in tiers
                        for k in ("misses", "expert_upload_bytes")):
        raise ValueError("Invalid Small prompt tier counters")
    misses = sum(t["misses"] for t in tiers)
    payload = sum(t["expert_upload_bytes"] for t in tiers)
    # Both formats have fixed payloads. Validate demand and speculative
    # bytes separately so misattribution cannot hide in a correct total.
    small, large = resident_bytes(0), resident_bytes(40)

    def validate(count, size):
        if (type(count) is not int or type(size) is not int or count < 0
                or not small * count <= size <= large * count
                or (size - small * count) % (large - small)):
            raise ValueError("Inconsistent Small prompt expert upload count or payload")

    validate(predicted["uploads"], predicted["upload_bytes"])
    validate(misses, payload - predicted["upload_bytes"])
    if "unused" in predicted or "unused_bytes" in predicted:
        unused, wasted = predicted.get("unused"), predicted.get("unused_bytes")
        validate(unused, wasted)
        # A valid subset must also leave a realizable mix of expert formats.
        validate(predicted["uploads"] - unused, predicted["upload_bytes"] - wasted)
    return predicted["uploads"] + misses


def prompt_slots(tiers, uploads):
    """Separate recycled and newly allocated expert slots per GPU, including prefetch."""
    devices = {}
    for tier in tiers:
        gpu, size, mx, reused, evicted, ns = (tier.get(k) for k in (
            "gpu", "expert_upload_bytes", "mxfp8_upload_bytes", "reused_slots", "evictions", "prompt_evict_ns"))
        if (any(type(v) is not int or v < 0 for v in (gpu, size, mx, reused, evicted, ns))
                or gpu in devices or mx > size):
            raise ValueError("Invalid prompt slot counters")
        small, rem = divmod(size - mx, resident_bytes(0))
        large, tail = divmod(mx, resident_bytes(40))
        if rem or tail or reused > min(evicted, small + large):
            raise ValueError("Invalid per-device upload or reuse")
        devices[gpu] = dict(gpu=gpu, nvfp4=small, mxfp8=large, reused=reused,
                            fresh=small + large - reused, freed=evicted - reused, eviction_ns=ns)
    if sum(d["fresh"] + d["reused"] for d in devices.values()) != uploads:
        raise ValueError("Device slot totals differ from physical uploads")
    return list(devices.values())


def check_solo_stripe(report, run, useful):
    stage = report.get("decode_stage", {})
    cpus = stage.get("cpus", [])
    remote, parallel = run.get("solo_remote"), run.get("solo_parallel")
    tiers = run.get("decode_expert_tiers", [])
    visits = 48 * useful
    policy = report.get("decode_eviction")
    control = (policy == "stripe-lru-v1" and report.get("scan_keep_rows") == 4
               and report.get("expert_pinned_mib") == 0 and not report.get("scan_rank_tail")
               and not report.get("scan_recycle") and not report.get("prompt_prefetch"))
    if (not (control or policy == "stripe-prompt-sqrt-lfu7-match32-v1")
            or report.get("layer_cut") != 24 or report.get("decode_peer")
            or stage.get("pinned_mib") != 12 or stage.get("chunk_mib") != 1
            or len(cpus) != 14 or any(type(cpu) is not int or cpu < 0 for cpu in cpus) or len(set(cpus)) != 14
            or type(remote) is not int or not 0 <= remote <= visits * 8
            or type(parallel) is not int or not 0 <= parallel <= min(visits, remote, visits * 8 - remote)
            or [t["gpu"] for t in tiers] != [0, 1]
            or any(type(t.get(k)) is not int or t[k] < 0 for t in tiers
                   for k in ("hits", "misses", "staged_upload_bytes", "pinned_upload_bytes", "expert_upload_bytes"))
            or sum(t["hits"] + t["misses"] for t in tiers) != visits * 8
            or any(t["misses"] < parallel or t["staged_upload_bytes"] + t["pinned_upload_bytes"]
                   != t["expert_upload_bytes"] for t in tiers)):
        raise ValueError("Invalid solo stripe ownership or refill evidence")


def summarize(path, *, wall_only=False, solo_turnover=False):
    report = json.loads(path.read_text())
    if report.get("frame_shadow") or report.get("frame_mode") == "checked":
        raise ValueError("Frame validation includes CPU oracle work")
    paired = "mode" in report
    mixed = report.get("mode") == "mixed"
    lengths = list(map(len, report["prompts"]))
    if "prompt_rounds" in report:
        rounds = report["prompt_rounds"]
        if (type(rounds) is not int or rounds < 2 or paired or report.get("generate") != 1
                or len(lengths) < 2 or not all(lengths) or len(report["runs"]) != rounds * len(lengths)
                or len(set(map(tuple, report["prompts"]))) != len(lengths)):
            raise ValueError("Invalid solo prefill rotation")
        reference = None
        for offset in range(0, len(report["runs"]), len(lengths)):
            panel = report["runs"][offset:offset + len(lengths)]
            identity = turnover_identity(dict(report, runs=panel))
            if any(len(r["tokens"]) != 1 for r in panel) or reference is not None and identity != reference:
                raise ValueError("Solo prefill rotation drift")
            reference = identity
    if solo_turnover:
        if (paired or report.get("turnover_width") or report.get("prompt_turnover") is not True
                or len(lengths) != len(report["runs"]) or not all(lengths)
                or len(set(map(tuple, report["prompts"]))) != len(lengths)):
            raise ValueError("Expected one unique solo prompt per run")
    elif (report.get("turnover_width") or report.get("prompt_turnover") or
            paired and report["mode"] not in ("serial", "overlap") and not (mixed and wall_only)):
        raise ValueError("Expected fixed prompts and separate prefill/decode intervals")
    signatures = {}
    routes = {}
    samples = []
    for i, r in enumerate(report["runs"]):
        if r.get("decode_capture") or r.get("continuation_trace"):
            raise ValueError("Expert capture timings include diagnostic I/O")
        if paired:
            prompts = lengths
            intervals, tokens = r["intervals"], r["tokens"]
            wall = r["wall"]
            ttft, elapsed = wall["ttft"], wall["seconds"]
            pre, dec = (None, None) if mixed else (r["prefill"]["seconds"], r["decode"]["seconds"])
            totals = wall["experts"]
            misses, uploaded = totals["misses"], totals["upload_bytes"]
            hits, storage = totals["hits"], totals.get("process_storage_read_bytes")
        else:
            prompts = [lengths[i % len(lengths)]]
            intervals, tokens = [r["decode_seconds"]], [r["tokens"]]
            pre, dec = r["prefill_seconds"], sum(intervals[0])
            ttft, elapsed = [pre], pre + dec
            tiers = r["expert_tiers"]
            misses, hits, uploaded = (sum(t[k] for t in tiers) for k in ("misses","hits","expert_upload_bytes"))
            storage = sum(r[k]["process_storage_read_bytes"] for k in ("prefill_ram","decode_ram"))
        count = sum(map(len, tokens))
        useful = count - len(prompts)
        if (len(prompts) != len(tokens) or len(ttft) != len(prompts) or
                any(len(seq) != len(gaps) + 1 for seq, gaps in zip(tokens, intervals, strict=True))
                or paired and count != wall["tokens"]
                or paired and not mixed and (useful != r["decode"]["tokens"]
                                              or sum(prompts) != r["prefill"]["tokens"])):
            raise ValueError("Inconsistent lane or phase counts")
        key = 0 if paired else i % len(lengths)
        first = r.get("prefill_logits_sha256")
        striped = report.get("continuation") == "scalar-stripe-v1"
        if striped:
            check_solo_stripe(report, r, useful)
        elif "solo_parallel" in r or "solo_remote" in r:
            raise ValueError("Unexpected solo stripe counters")
        if report.get("continuation") or first is not None:
            if (paired or (not striped and report.get("continuation") != "scalar-layer-owner-v1")
                    or report.get("frame_mode") != "device_rows"
                    or not 1 <= count <= report["generate"] or report["generate"] <= 1
                    or not isinstance(first, str) or len(first) != 64
                    or any(c not in "0123456789abcdef" for c in first)
                    or not 0 < r["prompt_body_seconds"] <= pre
                    or r.get("prompt_swap_bytes") != [0, 0] or r.get("decode_swap_bytes") != [0, 0]):
                raise ValueError("Invalid TC continuation evidence or sampled swap")
        if "decode_peer" in report or "peer_cumulative" in r:
            counters = r.get("peer_cumulative", [])
            if (report.get("decode_peer") != "mixed-remote-hits-v1" or not report.get("continuation")
                    or report.get("layer_cut") != 24 or len(counters) != 2):
                raise ValueError("Invalid decode peer profile")
            previous = report["runs"][i-1]["peer_cumulative"] if i else [[0, 0], [0, 0]]
            for (groups, rows), (old_groups, old_rows) in zip(counters, previous, strict=True):
                calls = groups - old_groups
                if not 0 <= calls <= 24 * useful or not calls <= rows - old_rows <= 7 * calls:
                    raise ValueError("Invalid mixed-route peer counts")
        signature = (tokens, r["logits_sha256"], first)
        if signatures.setdefault(key, signature) != signature:
            raise ValueError("Prediction or logit drift")
        # Identical logits can hide a divergent intermediate trace.
        # Compare recorded routes only within repetitions of the same prompt.
        digest = None
        if r.get("prompt_trace"):
            trace = path.with_name(f"prompt-{i}.jsonl")
            if not trace.is_file() or not trace.stat().st_size:
                raise ValueError(f"Missing prompt route capture at run {i}")
            sha = hashlib.sha256()
            with trace.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    sha.update(block)
            digest = sha.digest()
        if routes.setdefault(key, digest) != digest:
            raise ValueError(f"Prompt route drift at run {i}")
        if (elapsed <= 0 or useful < 0 or not mixed and (pre <= 0 or (useful and dec <= 0))
                or any(not 0 < t <= elapsed for t in ttft)
                or any(not 0 < t <= elapsed for lane in intervals for t in lane)):
            raise ValueError("Invalid phase timing")
        if paired and any(t + sum(lane) > elapsed + 1e-8
                          for t, lane in zip(ttft, intervals, strict=True)):
            raise ValueError("Lane completion outside wall interval")
        positions = sum(prompts) + useful
        demand = 8 * positions * (40 * resident_bytes(0) + 8 * resident_bytes(40))
        # Demand hits include prefetched slots. Charge every physical
        # byte to traffic, including unused predictions, only once.
        predicted = r.get("prefetch", {}).get("upload_bytes", 0)
        if bool(report.get("prompt_prefetch")) != ("prefetch" in r) or not 0 <= predicted <= uploaded:
            raise ValueError("Invalid Small prefetch accounting")
        if hits + misses != positions * 384 or uploaded - predicted > demand:
            raise ValueError("Expert accounting requires ordinary target forwards")
        samples.append(dict(outputs=count, useful=useful, ttft=ttft, wall=elapsed,
                            prefill=None if mixed else sum(prompts) / pre,
                            decode=useful / dec if useful and not mixed else None,
                            wall_tps=count / elapsed,
                            first_gap_ms=[v[0]*1000 if v else None for v in intervals],
                            max_gap_ms=[max(v)*1000 if v else None for v in intervals],
                            lane_tps=[len(v) / sum(v) if v else None for v in intervals],
                            hit_count=hits/(hits+misses), hit_bytes=1-(uploaded-predicted)/demand,
                            upload=uploaded, storage=storage,
                            intervals=[x for lane in intervals for x in lane]))
        if not paired and "prefill_expert_tiers" in r and "uploads" in r.get("prefetch", {}):
            samples[-1]["prompt_uploads"] = prompt_uploads(r)
            if solo_turnover or "prompt_rounds" in report:
                samples[-1]["prompt_upload_bytes"] = sum(
                    t["expert_upload_bytes"] for t in r["prefill_expert_tiers"])
                samples[-1]["prefetch"] = r["prefetch"]
                tiers = r["prefill_expert_tiers"]
                if any("mxfp8_upload_bytes" in t for t in tiers):
                    samples[-1]["prompt_slots"] = prompt_slots(tiers, samples[-1]["prompt_uploads"])
    if len(samples) < 2:
        raise ValueError("Need cold and repeat observations")
    # Solo rotations are independent controls. Never pool unseen prompts
    # with a repeat of the first prompt as a warm estimate.
    warm = samples[1:] if paired else samples[len(lengths):]
    if not warm:
        return dict(prompts=lengths, runs=samples, repeat=None, repeat_itl_ms=None)
    itl = sorted(x * 1000 for s in warm for x in s["intervals"])
    rates = {k: stats([s[k] for s in warm]) for k in ("prefill", "decode", "wall", "wall_tps", "hit_count", "hit_bytes", "upload", "storage")
             if all(s[k] is not None for s in warm)}
    for row in samples:
        del row["intervals"]
    result = dict(prompts=lengths, runs=samples, repeat=rates,
                  repeat_itl_ms=[itl[math.ceil(q*len(itl))-1] for q in (.5,.95,.99)] if itl else [])
    if "prompt_rounds" in report:
        # Match the external replay timer. Pool tokens and elapsed seconds
        # separately so long or slow prompts receive their actual weight.
        def phase(rows, tokens):
            seconds = [r["ttft"][0] for r in rows]
            return dict(requests=len(rows), tokens=tokens, seconds=sum(seconds),
                        pooled_tps=tokens / sum(seconds), ttft_s=stats(seconds),
                        upload_bytes=sum(r["upload"] for r in rows),
                        storage_bytes=sum(r["storage"] for r in rows))
        result["rotation"] = dict(first=phase(samples[:1], lengths[0]),
                                  fresh=phase(samples[1:len(lengths)], sum(lengths[1:])),
                                  revisits=phase(warm, sum(lengths) * (rounds - 1)))
    return result


def compare_decode_pins(control, candidate):
    return compare_solo_cache(control, candidate, reset=False)


def compare_solo_cache(control, candidate, *, reset):
    """Match distinct requests and charge prefill and decode to the same arm."""
    base, trial = [json.loads(path.read_text()) for path in (control, candidate)]
    rows = [report.pop("runs") for report in (base, trial)]
    policy = (dict(frequency_cache=True, frequency_rows=64, frequency_mru=True, frequency_reset=True)
              if reset else dict(pin_decode=True))
    for key, value in policy.items():
        if key in base["cache"] or trial["cache"].pop(key, None) != value:
            raise ValueError("Unexpected solo cache policy")
    if (base != trial or not base["expert_pinned_mib"] or base["generate"] < 2
            or reset and (base["cache"].get("pin_decode") or base["cache"].get("frequency_prefill_only"))):
        raise ValueError("Mismatched solo cache settings")
    for a, b in zip(*rows, strict=True):
        digest = a["logits_sha256"]
        if (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or digest != b["logits_sha256"] or a["tokens"] != b["tokens"]):
            raise ValueError("Solo cache policy changed target output")
        for r in (a, b):
            for pre, dec, total in zip(r["prefill_expert_tiers"], r["decode_expert_tiers"],
                                       r["expert_tiers"], strict=True):
                for key in ("expert_upload_bytes", "pinned_upload_bytes"):
                    if pre[key] + dec[key] != total[key]:
                        raise ValueError("Phase traffic does not match request total")
    if not reset and any(t["pinned_upload_bytes"] for t in rows[1][0]["prefill_expert_tiers"]):
        raise ValueError("Decode pins were used before the first decode")

    for path in (control, candidate):
        summarize(path, solo_turnover=True)
    return [dict(first=solo_phase(arm[:1]), fresh=solo_phase(arm[1:])) for arm in rows]


def solo_phase(items):
    gaps = sorted(t for r in items for t in r["decode_seconds"])
    elapsed = sum(gaps)
    if not gaps or any(not r["decode_seconds"] for r in items):
        raise ValueError("Missing decode intervals")
    if gaps[0] <= 0 or not math.isfinite(elapsed):
        raise ValueError("Invalid decode intervals")
    # Phase changes may stall once per request, below the pooled p99.
    first = [r["decode_seconds"][0] for r in items]
    prefill = sum(r["prefill_seconds"] for r in items)
    result = dict(requests=len(items), useful=len(gaps), prefill_s=prefill, decode_s=elapsed,
                  decode_tps=len(gaps) / elapsed, wall_s=prefill + elapsed,
                  first_itl_median_ms=1000 * median(first), first_itl_max_ms=1000 * max(first),
                  p95_ms=1000 * gaps[math.ceil(.95 * len(gaps)) - 1],
                  p99_ms=1000 * gaps[math.ceil(.99 * len(gaps)) - 1])
    # Split each request before pooling. A faster cache handoff can hide
    # a regression later in decode. The first token belongs to prefill.
    if all(len(r["decode_seconds"]) > 128 for r in items):
        windows = {}
        for label, part in (("first_128", slice(128)), ("remaining", slice(128, None))):
            times = sorted(t for r in items for t in r["decode_seconds"][part])
            duration = sum(times)
            windows[label] = dict(useful=len(times), decode_s=duration, decode_tps=len(times) / duration,
                                  p99_ms=1000 * times[math.ceil(.99 * len(times)) - 1])
        result["decode_windows"] = windows
    for name in ("prefill", "decode"):
        stages = [t for r in items for t in r[name + "_expert_tiers"]]
        if not stages or any(not 0 <= t["pinned_upload_bytes"] <= t["expert_upload_bytes"] for t in stages):
            raise ValueError("Invalid pinned upload count")
        result[name] = {k: sum(t[k] for t in stages) for k in ("expert_upload_bytes", "pinned_upload_bytes")}
        result[name]["storage_bytes"] = sum(r[name + "_ram"]["process_storage_read_bytes"] for r in items)
    return result


def compare_peer(control, candidate):
    """Require the same prompt and scalar numerical path, with live work on both peers."""
    local, peer = [json.loads(p.read_text()) for p in (control, candidate)]
    baseline, trial = local.pop("runs"), peer.pop("runs")
    if (peer.pop("decode_peer", None) != "mixed-remote-hits-v1" or local != peer
            or local.get("continuation") != "scalar-layer-owner-v1"
            or local.get("decode_eviction") != "remote-layers-first-v1"
            or len(baseline) != len(trial) or not trial):
        raise ValueError("Mismatched Small decode peer arms")
    summaries = [summarize(path) for path in (control, candidate)]
    for left, right in zip(baseline, trial, strict=True):
        if (len(left["tokens"]) < 2 or sum(left["tc_picks"]) <= 0
                or any(left[k] != right[k] for k in ("tokens", "logits_sha256",
                                                     "prefill_logits_sha256", "tc_picks"))):
            raise ValueError("Small peer decode diverged")
    counts = trial[-1]["peer_cumulative"]
    if not all(groups > 0 for groups, rows in counts):
        raise ValueError("Missing peer work in one direction")
    return dict(local=summaries[0], peer=summaries[1], peer_counts=counts)


def verification_costs(greedy, trial):
    """Match verifier wall times to the same committed greedy positions."""
    totals = dict(target_ms=0., commit_ms=0., other_ms=0.)
    uploads = [0] * len(trial["decode_upload_bytes"])
    offset = 0
    elapsed = 0.
    for kind in ("hit", "miss", "tail"):
        for metric in ("greedy_ms", "mtp_ms", "upload_mib"):
            totals[f"{kind}_{metric}"] = 0.
    # Isolate the prefill handoff. One verification step can commit
    # either one or two tokens, so retain the actual denominator.
    for phase in ("first", "next3", "rest"):
        for metric in ("committed", "upload_mib", "target_ms"):
            totals[f"{phase}_{metric}"] = 0
    for step, block in enumerate(trial["blocks"]):
        target = block["target_seconds"]
        commit = block["commit_seconds"]
        if not math.isfinite(target) or target <= 0 or not math.isfinite(commit) or commit < 0:
            raise ValueError("Invalid verifier time")
        for i, size in enumerate(block["upload_bytes"]):
            if i >= len(uploads) or type(size) is not int or size < 0:
                raise ValueError("Invalid verifier traffic")
            uploads[i] += size
        if len(block["upload_bytes"]) != len(uploads):
            raise ValueError("Missing verifier stage")
        duration = block["seconds"] + target + commit
        elapsed += duration
        end = offset + block["rows"] - block["discarded"]
        kind = "tail" if not block["proposals"] else "hit" if block["accepted"] else "miss"
        totals[f"{kind}_greedy_ms"] += 1000 * sum(greedy["decode_seconds"][offset:end])
        totals[f"{kind}_mtp_ms"] += 1000 * duration
        mib = sum(block["upload_bytes"]) / 2**20
        totals[f"{kind}_upload_mib"] += mib
        phase = "first" if step == 0 else "next3" if step < 4 else "rest"
        totals[f"{phase}_committed"] += end - offset
        totals[f"{phase}_upload_mib"] += mib
        totals[f"{phase}_target_ms"] += 1000 * target
        totals["target_ms"] += 1000 * target
        totals["commit_ms"] += 1000 * commit
        offset = end
    if elapsed > trial["decode"] or uploads != trial["decode_upload_bytes"]:
        raise ValueError("Verifier breakdown disagrees with decode totals")
    steps = len(trial["blocks"])
    if not steps or offset != len(greedy["decode_seconds"]):
        raise ValueError("Incomplete committed verifier interval")
    totals["other_ms"] = 1000 * (trial["decode"] - elapsed)
    # At fixed proposals, each verification step must fit inside the
    # matched greedy budget, including draft, commit and scheduling.
    totals["greedy_budget_ms_per_step"] = 1000 * sum(greedy["decode_seconds"]) / steps
    totals["target_ms_per_step"] = totals["target_ms"] / steps
    totals["non_target_ms_per_step"] = (1000 * trial["decode"] - totals["target_ms"]) / steps
    return totals


def matched_scalar(paths, ref, trial):
    """Bracket striped MTP with real single-row continuations using the same staged LRU."""
    if ("target_stage" not in trial or len(paths) != 2 or paths[0].samefile(paths[1])
            or ref.get("expert_pinned_mib") != 0 or ref.get("layer_cut") != 24):
        raise ValueError("Expected distinct staged MTP controls")
    expected = dict(ref, scan_keep_rows=4, continuation="scalar-stripe-v1",
                    decode_eviction=trial.get("target_eviction", "stripe-lru-v1"), decode_stage=trial["target_stage"])
    expected.pop("runs")
    panels = []
    for path in paths:
        report = json.loads(path.read_text())
        runs = report.pop("runs")
        if report != expected:
            raise ValueError("Mismatched scalar placement or staging")
        summarize(path)
        for a, b in zip(ref["runs"], runs, strict=True):
            if (any(a[k] != b[k] for k in ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))
                    or any(t["pinned_upload_bytes"] for t in b["decode_expert_tiers"])):
                raise ValueError("Mismatched staged scalar evidence")
        panels.append(runs)
    return panels


def compare_mtp(control, candidate, *, uncached=None, captured=None, separate=None, matched=None):
    """Count only committed tokens after the first prediction, including corrections."""
    ref, trial = (json.loads(path.read_text()) for path in (control, candidate))
    if "diagnostic" in trial:
        raise ValueError("MTP traces include capture overhead")
    prompts = ref["prompts"]
    length = ref["generate"]
    inputs = width = length
    if length == 128 and "prefill_profile" in ref and ref.get("prefill_width") in (1024, 2048):
        width = ref["prefill_width"]
        inputs = width - length
    if (length not in (64, 128) or len(prompts) != 2 or prompts[0] == prompts[1]
            or set(map(len, prompts)) != {inputs} or len(ref["runs"]) != 14
            or (length == 128 and (ref.get("prefill_width") != width or trial.get("prefill_width") != width))
            or trial["target"] != ref["revision"] or not trial["independent_greedy"]
            or trial.get("no_peer_access", False) != ref.get("cache", {}).get("no_peer_access", False)
            or trial.get("pin_decode", False) != ref.get("cache", {}).get("pin_decode", False)
            or trial["target_width"] != 2):
        raise ValueError("Expected matched 64+64, 128+128, native 896+128 or 1920+128 width-two verification")
    native = trial.get("native_target")
    if native is not None or "prefill_profile" in ref:
        if (not isinstance(native, dict) or native.get("prefill_profile") != "native-nvfp4x4-f32-v1"
                or native.get("frame_mode") != "device_rows" or native.get("continuation") != "scalar-layer-owner-v1"
                or length != 128 or not isinstance(native.get("expert_gemm"), dict)
                or native["expert_gemm"].get("profile") not in (
                    "lt-e2m1x4-128col-nosplit-v1", "lt-e2m1x4-128-1024col-cut128-nosplit-v1")
                or not isinstance(native.get("mx_gemm"), dict)
                or native["mx_gemm"].get("profile") != "lt-128col-nosplit-v1"
                or not native.get("dense_profile") or not native.get("attention_profile")
                or any(ref.get(k) != v for k, v in native.items())):
            raise ValueError("Mismatched native verifier profile")
        for a, b in zip(ref["runs"], trial["runs"], strict=True):
            counts = b["tc_picks"]
            if (len(counts) != 2 or any(type(n) is not int or n <= 0 for n in counts)
                    or sum(counts) != inputs * 48 * 8 or counts != a["tc_picks"]
                    or len(b["prefill_logits_sha256"]) != 64
                    or b["prefill_logits_sha256"] != a["prefill_logits_sha256"]):
                raise ValueError("Native prefill evidence mismatch")
    placement = trial.get("target_experts", "temporal-pair-v1")
    if "target_eviction" in trial and ("target_stage" not in trial or
                                       trial["target_eviction"] != "stripe-prompt-sqrt-lfu7-match32-v1"):
        raise ValueError("Invalid verifier eviction policy")
    if "target_stage" in trial:
        stage = trial["target_stage"]
        cpus = stage.get("cpus") if isinstance(stage, dict) else None
        digest = stage.get("sha256") if isinstance(stage, dict) else None
        if (placement != "temporal-stripe-keep4-v1" or ref.get("expert_pinned_mib") != 0
                or not isinstance(cpus, list) or len(cpus) != 14
                or any(type(cpu) is not int or not 0 <= cpu < 1024 for cpu in cpus)
                or len(set(cpus)) != 14 or stage.get("pinned_mib") != 12 or stage.get("chunk_mib") != 1
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid verifier staging configuration")
        for run in trial["runs"]:
            sizes = run.get("decode_staged_bytes")
            if (not isinstance(sizes, list) or len(sizes) != 2 or any(type(n) is not int or n < 0 for n in sizes)
                    or sizes != run.get("decode_upload_bytes") or run.get("decode_pinned_bytes") != [0, 0]
                    or any("upload_bytes" not in b for b in run["blocks"])):
                raise ValueError("Inconsistent verifier staging traffic")
    elif any("decode_staged_bytes" in r for r in trial["runs"]):
        raise ValueError("Missing verifier staging configuration")
    if placement == "temporal-stripe-keep4-v1":
        if not native or trial.get("no_peer_access") is not True:
            raise ValueError("Striped verification requires unmapped native prefill")
        for run in trial["runs"]:
            layers = sum(b["rows"] == 2 for b in run["blocks"]) * 48
            remote, refills = run.get("remote_picks"), run.get("parallel_refills")
            if (type(remote) is not int or not 0 < remote < layers * 16
                    or type(refills) is not int or not 0 <= refills <= layers):
                raise ValueError("Invalid striped verification counters")
    elif placement != "temporal-pair-v1":
        raise ValueError("Invalid target expert placement")
    controls = [(path, key, value) for path, key, value in (
        (uncached, "draft_history", "committed-tiles8-v1"),
        (captured, "draft_pick", "device-first-max-v1"),
        (separate, "target_experts", placement)) if path is not None]
    if len(controls) > 1:
        raise ValueError("Compare only one draft change at a time")
    if "draft_pick" in trial and (trial["draft_pick"] != "device-first-max-v1"
                                  or trial.get("draft_history") != "committed-tiles8-v1"):
        raise ValueError("Invalid draft token profile")
    if "target_experts" in trial and ("draft_pick" not in trial or separate is None):
        raise ValueError("Grouped verification requires a separate-row control")
    if controls:
        path, key, value = controls[0]
        baseline = json.loads(path.read_text())
        excluded = ("runs", key, "target_stage", "target_eviction") if separate is not None else ("runs", key)
        if (trial.get(key) != value or key in baseline
                or {k: v for k, v in trial.items() if k not in excluded}
                != {k: v for k, v in baseline.items() if k != "runs"}):
            raise ValueError("Mismatched draft cache profiles")
        for a, b in zip(baseline["runs"], trial["runs"], strict=True):
            if native and any(a.get(k) != b[k] for k in ("prefill_logits_sha256", "tc_picks")):
                raise ValueError("Native verifier control prefill mismatch")
            if separate is not None and not (a.get("dense_rows") is True and b.get("dense_rows") is True):
                raise ValueError("Both verifier arms must group dense rows")
            for key in ("case", "prompt", "tokens", "logits_sha256", "mode", "draft_prefix"):
                if a[key] != b[key]:
                    raise ValueError("Draft cache changed verification")
            for x, y in zip(a["blocks"], b["blocks"], strict=True):
                if any(x[k] != y[k] for k in ("proposals", "accepted", "correction", "rows", "discarded")):
                    raise ValueError("Draft cache changed proposal or disposition")
    panels = matched_scalar(matched, ref, trial) if matched is not None else []
    samples = []
    signatures = {}
    trace = {"target_seconds", "commit_seconds", "upload_bytes"}
    traced = any(trace.intersection(block) for run in trial["runs"] for block in run["blocks"])
    for i, (a, b) in enumerate(zip(ref["runs"], trial["runs"], strict=True)):
        tokens = a["tokens"]
        useful = len(tokens) - 1
        signature = (tokens, a["logits_sha256"])
        if (signatures.setdefault(i % 2, signature) != signature
                or b["mode"] != "verify" or b["case"] != i or b["prompt"] != prompts[i % 2]
                or not b["draft_prefix"] or b["tokens"] != tokens
                or b["logits_sha256"] != a["logits_sha256"]
                or not 1 <= useful < length or len(a["decode_seconds"]) != useful):
            raise ValueError("Verification mismatch or empty decode")
        committed = accepted = proposed = 0
        draft_seconds = 0.0
        for block in b["blocks"]:
            if not math.isfinite(block["seconds"]) or block["seconds"] <= 0:
                raise ValueError("Invalid proposal time")
            if block["proposals"]:
                draft_seconds += block["seconds"]
            rows, keep = block["rows"], block["rows"] - block["discarded"]
            ids, hits = block["proposals"], block["accepted"]
            if (rows != min(2, length - 1 - committed) or len(ids) != rows - 1
                    or not 1 <= keep <= rows or committed + keep > useful
                    or hits != int(bool(ids) and ids[0] == tokens[committed + 1])
                    or (keep == 2 and hits != 1)
                    or (hits and keep == 1 and committed + keep != useful)
                    or block["correction"] != (tokens[committed + 1] if ids and not hits else None)):
                raise ValueError("Inconsistent draft disposition")
            committed += keep
            accepted += hits
            proposed += len(ids)
        if committed != useful:
            raise ValueError("Missing or duplicated committed output")
        if any(not math.isfinite(t) or t <= 0 for t in [*a["decode_seconds"], b["decode"]]):
            raise ValueError("Invalid decode time")
        if draft_seconds > b["decode"]:
            raise ValueError("Proposal time exceeds decode")
        if traced and any(not trace.issubset(block) for block in b["blocks"]):
            raise ValueError("Incomplete verifier measurements")
        costs = verification_costs(a, b) if traced else {}
        if panels:
            for label, panel in zip(("before", "after"), panels, strict=True):
                scalar = panel[i]
                seconds = sum(scalar["decode_seconds"])
                aligned = verification_costs(scalar, b)
                for kind in ("hit", "miss", "tail"):
                    ordinary = aligned[f"{kind}_greedy_ms"]
                    costs[f"{label}_{kind}_scalar_ms"] = ordinary
                    costs[f"{label}_{kind}_delta_ms"] = costs[f"{kind}_mtp_ms"] - ordinary
                costs[label + "_target_budget_ms"] = (aligned["greedy_budget_ms_per_step"]
                                                       - costs["non_target_ms_per_step"])
                costs[label + "_scalar_tps"] = useful / seconds
                costs[label + "_decode_speedup"] = seconds / b["decode"]
                costs[label + "_wall_speedup"] = ((scalar["prefill_seconds"] + seconds) /
                                                  (b["prefill"] + b["decode"]))
                costs[label + "_scalar_mib"] = sum(t["expert_upload_bytes"]
                                                    for t in scalar["decode_expert_tiers"]) / useful / 2**20
        samples.append(dict(**costs, greedy=useful / sum(a["decode_seconds"]), mtp=useful / b["decode"],
                            draft_ms=1000 * draft_seconds,
                            useful=useful, steps=len(b["blocks"]), accepted=accepted,
                            proposed=proposed, per_step=useful / len(b["blocks"])))
    # An accepted block can save time, and draft overhead alone can exceed the budget.
    warm = [{k: stats([s[k] for s in samples[2+i::2]], signed=k.endswith(("_delta_ms", "_target_budget_ms")))
             for k in samples[0]} for i in range(2)]
    result = dict(runs=samples, warm=warm)
    if panels:
        # Keep the shared prompt arithmetic separate from continuation placement.
        result["prefill"] = {k: native[k] for k in ("prefill_profile", "attention_profile",
                                                    "dense_profile", "mx_gemm", "expert_gemm")}
        result["decode"] = dict(attention=native.get("decode_attention"),
                                scalar="scalar-stripe-v1", verifier=placement,
                                eviction=trial.get("target_eviction", "stripe-lru-v1"), stage=trial["target_stage"])
    return result


def turnover_identity(report):
    """Compare prompts and numerical evidence independently of expert residency."""
    signatures = []
    for n, run in zip(map(len, report["prompts"]), report["runs"], strict=True):
        digest = run["logits_sha256"]
        picks = run["tc_picks"]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or run.get("prompt_trace") or run.get("prompt_swap_bytes") != [0, 0]
                or len(picks) != 2 or any(type(v) is not int or v < 0 for v in picks)
                or sum(picks) != n * 48 * 8):
            raise ValueError("Invalid prediction, selection count, trace or swap evidence")
        signatures.append((run["tokens"], digest, run.get("prefill_logits_sha256"), picks))
    return {k: v for k, v in report.items() if k != "runs"}, signatures


def compare_prefetch_turnover(paths):
    """Last/first/last seed on identical changing prompts, excluding process start."""
    reference = None
    arms = []
    for path, seed in zip(paths, (None, "previous-first-window-v1", None), strict=True):
        report = json.loads(path.read_text())
        result = summarize(path, solo_turnover=True)
        if (report.pop("prefetch_seed", None) != seed
                or report.get("prompt_prefetch") != "previous-window-yield-v1"
                or report.get("cache", {}).get("no_peer_access") is not True):
            raise ValueError("Expected unmapped last/first/last window prediction")
        identity = turnover_identity(report)
        if reference is None:
            reference = identity
        if reference != identity:
            raise ValueError("Turnover configuration, prompt order or predictions differ")
        cold, *fresh = result["runs"]
        seconds = [r["ttft"][0] for r in fresh]
        if not any(r["prefetch"]["uploads"] for r in fresh):
            raise ValueError("No active prefetch on fresh prompts")
        arms.append(dict(first_s=cold["ttft"][0], fresh_s=seconds,
                         fresh_tps=sum(result["prompts"][1:]) / sum(seconds),
                         fresh_upload_bytes=sum(r["prompt_upload_bytes"] for r in fresh),
                         fresh_unused_bytes=sum(r["prefetch"]["unused_bytes"] for r in fresh),
                         storage_bytes=sum(r["storage"] for r in result["runs"])))
    return arms


def compare_prefill(paths, *, prompt_ep=None, prompt_scan=False, pin_after_mib=None,
                    resident_frames=False, device_rows=False, pin_mx=False, prompt_prefetch=False,
                    prefetch_yield=False, prefetch_next_mx=False, wide_lt=False):
    """Fixed prompt A/B/A. Compare repeat positions, excluding each process start."""
    arms = []
    reference = None
    for index, path in enumerate(paths):
        result = summarize(path)
        config = json.loads(path.read_text())
        if wide_lt:
            expected = "lt-128-1024col-cut512-nosplit-v1" if index == 1 else "lt-128col-nosplit-v1"
            if (prompt_ep or prompt_scan or pin_after_mib is not None or resident_frames or device_rows
                    or pin_mx or prompt_prefetch or prefetch_yield or prefetch_next_mx
                    or config.pop("expert_gemm", None) != dict(profile=expected, algorithms=[[67, 67]] * 2)):
                raise ValueError("Expected fixed / wide / fixed expert GEMM with algorithm 67")
        if prefetch_yield or prefetch_next_mx:
            baseline, trial = "previous-window-ram-v1", "previous-window-yield-v1"
            if prefetch_next_mx:
                baseline, trial = trial, "next-mx-yield-v1"
                if prefetch_yield or index == 1 and not all(
                        0 < r["prefetch"].get("early_bytes", 0) <= r["prefetch"]["upload_bytes"]
                        for r in config["runs"][1:]):
                    raise ValueError("Expected early MX transfers on every warm trial request")
            expected = trial if index == 1 else baseline
            if (prompt_prefetch or resident_frames or device_rows or prompt_ep or prompt_scan
                    or pin_mx or pin_after_mib is not None
                    or config.pop("prompt_prefetch", None) != expected
                    or config.get("prefetch_min_rows") != 8192
                    or config.get("expert_placement") != "prompt-even-odd-parallel"
                    or config.get("prompt_eviction") != "previous-layer-mru-v1"
                    or any(r.get("prompt_swap_bytes") != [0, 0] for r in config["runs"])
                    or not any(r["prefetch"]["upload_bytes"] for r in config["runs"][1:])
                    or index == 1 and not any(r["prefetch"].get("deferred", 0) > 0 for r in config["runs"][1:])):
                raise ValueError("Expected active prefetch with deferral on the middle arm")
        if prompt_prefetch:
            expected = "previous-window-ram-v1" if index == 1 else None
            if (resident_frames or device_rows or prompt_ep or prompt_scan or pin_mx or pin_after_mib is not None
                    or config.pop("prompt_prefetch", None) != expected
                    or config.pop("prefetch_min_rows", None) not in ((None, 8192) if index == 1 else (None,))
                    or config.get("expert_placement") != "prompt-even-odd-parallel"
                    or config.get("prompt_eviction") != "previous-layer-mru-v1"
                    or any(r.get("prompt_swap_bytes") != [0, 0] for r in config["runs"])
                    or index == 1 and not any(r["prefetch"]["upload_bytes"] for r in config["runs"])):
                raise ValueError("Expected fixed striped scan and measured prefetch on the middle arm")
        if pin_mx:
            expected = list(range(40, 48)) if index == 1 else None
            if (resident_frames or device_rows or prompt_ep or prompt_scan or pin_after_mib is not None
                    or config.get("cache", {}).pop("pin_layers", None) != expected):
                raise ValueError("Expected fixed settings with pinned MX layers only on trial")
        if device_rows:
            if (resident_frames or prompt_ep or prompt_scan or pin_after_mib is not None
                    or config.pop("frame_mode", None) != ("device_rows" if index == 1 else "resident")):
                raise ValueError("Expected resident frames with host / device / host row transfers")
        if resident_frames:
            if (prompt_ep or prompt_scan or pin_after_mib is not None
                    or config.pop("frame_mode", None) != ("resident" if index == 1 else None)):
                raise ValueError("Expected host / resident / host frames with fixed expert policy")
        if pin_after_mib is not None:
            if (pin_after_mib <= 0 or prompt_scan or prompt_ep
                    or config.get("prompt_eviction") != "previous-layer-mru-v1"
                    or config.get("expert_placement") != "prompt-even-odd-parallel"
                    or config.get("cache", {}).pop("pin_after_mib", None) != (pin_after_mib if index == 1 else 0)):
                raise ValueError("Expected fixed striped scan with one delayed pin arm")
        if prompt_scan:
            expected = "previous-layer-mru-v1" if index == 1 else None
            if (config.pop("prompt_eviction", None) != expected or not config.get("expert_placement")
                    or prompt_ep):
                raise ValueError("Expected fixed striped placement and LRU / scan / LRU")
        if prompt_ep:
            expected = "prompt-even-odd-" + prompt_ep if index == 1 else None
            if config.pop("expert_placement", None) != expected:
                raise ValueError("Expected layer / striped / layer expert placement")
        runs = config.pop("runs")
        if any(any(run.get("prompt_swap_bytes", ())) for run in runs):
            raise ValueError("Process swap observed at a prompt boundary")
        if any(run.get("prompt_trace") for run in runs):
            raise ValueError("Route captures include diagnostic I/O")
        if config.get("generate") != 1 or len(config["prompts"]) != 1:
            raise ValueError("Expected one fixed prompt and one prediction")
        first = runs[0]
        digest = first["logits_sha256"]
        if not isinstance(digest, str) or len(bytes.fromhex(digest)) != 32:
            raise ValueError("Expected full logit digest")
        identity = config, len(runs), first["tokens"], digest
        if reference is None:
            reference = identity
        if identity != reference:
            raise ValueError("Configuration, repetitions or predictions differ across arms")
        arms.append([x["prefill"] for x in result["runs"]])
    return reversal(arms)


def check_admission(report, index):
    enabled = index == 1
    if (report.get("frequency_prefill_only")
            or report.pop("frequency_rows") != (64 if enabled else 0)
            or any(report.pop(k) is not enabled for k in
                   ("frequency_cache", "frequency_mru", "frequency_reset"))):
        raise ValueError("Expected LRU, cohort frequency reset and LRU")


def compare_mixed(directory, reference):
    """Include every queued request in a matched mixed-workload comparison."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
    from inkling2_small_pipeline import qualify

    solo = json.loads(reference.read_text())
    if (solo.get("generate") != 128 or solo.get("prefill_width") != 128
            or len(solo["prompts"]) != 24 or any(len(p) != 128 for p in solo["prompts"])):
        raise ValueError("Expected 24 independent 128-position controls")
    baseline = None
    results = {}
    for name, workers in (("before", 4), ("bounded", 2), ("after", 4)):
        report = json.loads((directory / name / "pipeline.json").read_text())
        if (report.get("mixed_workers") != workers or report["profile"] != solo["profile"]
                or len(report["runs"]) != 6 or report["prefill_width"] != 128):
            raise ValueError("Unexpected mixed turnover panel")
        qualify(solo, report)
        runs = report.pop("runs")[1:]
        del report["mixed_workers"]
        if baseline is None:
            baseline = report
        if report != baseline:
            raise ValueError("Mixed settings differ")
        walls = [r["wall"] for r in runs]
        gaps = [lane for r in runs for lane in r["intervals"]]
        ttft = [t for w in walls for t in w["ttft"]]
        if not all(gaps):
            raise ValueError("Need second emissions for all requests")
        itl = sorted(t * 1000 for lane in gaps for t in lane)
        results[name] = dict(
            wall_tps=sum(w["tokens"] for w in walls) / sum(w["seconds"] for w in walls),
            cohort_tps=[w["tokens"] / w["seconds"] for w in walls],
            queue_s=stats(t for w in walls for t in w["queue_s"]), ttft_s=stats(ttft),
            second_s=stats(t + g[0] for t, g in zip(ttft, gaps)),
            finish_s=stats(t + sum(g) for t, g in zip(ttft, gaps)),
            first_gap_s=stats(g[0] for g in gaps),
            itl_ms=[itl[math.ceil(p * len(itl) / 100) - 1] for p in (50, 95, 99, 100)],
            upload_gib=sum(w["experts"]["upload_bytes"] for w in walls) / 2**30)
    return results


def compare_turnover(directory, joint=None, leading=None):
    """Compare equal work on disjoint cohorts. Never treat them as repeats."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
    from inkling2_small_pipeline import qualify

    solo = json.loads((directory / "reference/generation.json").read_text())
    if (not solo.get("prompt_turnover") or len(solo["prompts"]) != 28
            or any(len(p) != 128 for p in solo["prompts"]) or solo["generate"] != 128):
        raise ValueError("Expected 28 independent 128-position controls")
    controls = None
    samples = {}
    arms = [directory / "before", directory / "reset", directory / "after"]
    if leading is not None and joint is None:
        raise ValueError("Alternate leading control requires a joint panel")
    width = None
    if joint is not None:
        arms = [leading or directory / "reset", joint / "joint", joint / "after"]
    for index, arm in enumerate(arms):
        report = json.loads((arm / "pipeline.json").read_text())
        if (report["mode"] != "overlap" or report["turnover_width"] != 4 or report["paired_decode"]
                or report["profile"] != solo["profile"] or report["prefill_width"] != solo["prefill_width"]):
            raise ValueError("Expected matching independent four-lane execution")
        qualify(solo, report)
        runs = report.pop("runs")
        if report.pop("joint_prompt", False) is not (joint is not None and index == 1):
            raise ValueError("Unexpected joint prompt arm")
        if joint is not None and index == 1:
            width = report.pop("joint_width", 4)
        check_admission(report, index if joint is None else 1)
        if controls is None:
            controls = report
        if controls != report:
            raise ValueError("Admission control configuration differs")
        rows = []
        previous = 0
        for r in runs:
            wall = r["wall"]
            if any(not 2 <= len(seq) <= 128 for seq in r["tokens"]):
                raise ValueError("Invalid decode length")
            gaps = sorted(t * 1000 for lane in r["intervals"] for t in lane)
            row = dict(first_ttft=min(wall["ttft"]), last_ttft=max(wall["ttft"]), wall_s=wall["seconds"],
                       itl_ms=[gaps[math.ceil(q*len(gaps))-1] for q in (.5,.95,.99,1)])
            row["overlap_lower_s"] = r["prefill"]["overlap_lower_seconds"]
            if all("prompt_copy_ns" in t for t in r.get("tiers", [])) and r.get("tiers"):
                total = sum(t["prompt_copy_ns"] for t in r["tiers"])
                if total < previous:
                    raise ValueError("Regressing upload counter")
                row["upload_call_s"] = (total - previous)/1e9
                previous = total
            for phase in ("prefill", "decode", "wall"):
                data = r[phase]
                traffic = data["experts"]
                row[phase] = dict(tokens=data["tokens"], seconds=data["seconds"],
                                  tps=data["tokens"]/data["seconds"], upload=traffic["upload_bytes"],
                                  reads=traffic["pread_bytes"], storage=traffic["process_storage_read_bytes"])
            rows.append(row)
        samples[("before", "joint", "after")[index] if joint is not None else arm.name] = rows
    result = {}
    for phase in ("prefill", "decode", "wall"):
        arms = [[r[phase] for r in rows] for rows in samples.values()]
        summary = reversal([[r["tps"] for r in arm] for arm in arms])
        summary["distinct_after_first"] = summary.pop("repeats")
        summary["first_cohort"] = summary.pop("cold")
        summary["post_first_median_min_max"] = summary.pop("warm")
        summary["post_first_pooled_tps"] = [
            sum(r["tokens"] for r in arm[1:])/sum(r["seconds"] for r in arm[1:]) for arm in arms]
        result[phase] = summary
    return dict(samples=samples, comparisons=result, joint_width=width)


def compare_schedule(paths, *, quantum=False, admission=False):
    """Only wall and emission timings remain comparable across a phase barrier."""
    arms, reference = [], None
    if quantum and admission:
        raise ValueError("Change one policy at a time")
    modes = ("mixed",)*3 if quantum else ("overlap", "mixed", "overlap")
    if admission:
        modes = ("overlap",)*3
    for index, (path, mode) in enumerate(zip(paths, modes, strict=True)):
        report = json.loads(path.read_text())
        runs = report.pop("runs")
        if (report.pop("mode") != mode or len(runs) != 7 or report.get("paired_decode")
                or len(report["prompts"]) not in (2, 4)
                or any(min(map(len, r["tokens"])) < 2 for r in runs)):
            raise ValueError("Expected fixed independent scheduling panel")
        if admission:
            if len(report["prompts"]) != 4:
                raise ValueError("Expected four fixed requests")
            check_admission(report, index)
        if quantum:
            length = len(report["prompts"][0])
            width = report.pop("prefill_width")
            if (length % 2 or any(len(p) != length for p in report["prompts"])
                    or width != (length // 2 if index == 1 else length)):
                raise ValueError("Expected full, half and full prefill widths")
        digests = runs[0]["logits_sha256"]
        if len(digests) != len(report["prompts"]) or any(len(bytes.fromhex(d)) != 32 for d in digests):
            raise ValueError("Expected a complete logit digest per lane")
        identity = report, runs[0]["tokens"], digests
        if reference is None:
            reference = identity
        if reference != identity:
            raise ValueError("Schedule configuration or output differs")
        arms.append(summarize(path, wall_only=True)["runs"])
    result = {key: reversal([[metric(r) for r in arm] for arm in arms]) for key, metric in (
        ("wall_tps", lambda r: r["wall_tps"]),
        ("worst_first_gap_ms", lambda r: max(r["first_gap_ms"])),
        ("worst_gap_ms", lambda r: max(r["max_gap_ms"])),
        ("first_ttft", lambda r: min(r["ttft"])),
        ("last_ttft", lambda r: max(r["ttft"])),
        ("mean_second_token_s", lambda r: (sum(r["ttft"]) + sum(r["first_gap_ms"]) / 1000)
         / len(r["ttft"])))}
    if admission:
        for phase in ("prefill", "decode"):
            result[phase] = reversal([[r[phase] for r in arm] for arm in arms])
    # Fully resident controls can have zero uploads, so report absolute traffic.
    result["warm_upload_bytes"] = [stats([r["upload"] for r in arm[1:]]) for arm in arms]
    return result


def compare_decode_clip(paths):
    """Bracket single-row clip v3 with v2 at fixed prompt, budget and arithmetic."""
    reports = [json.loads(p.read_text()) for p in paths]
    runs = [r.pop("runs") for r in reports]
    before, candidate, after = reports
    if (before != after or before.get("decode_attention") != "contiguous-query-tile-v2"
            or candidate != dict(before, decode_attention="contiguous-query-tile-v3")
            or before.get("continuation") != "scalar-layer-owner-v1" or len(before["prompts"]) != 1
            or len(runs[0]) < 7 or len({len(arm) for arm in runs}) != 1):
        raise ValueError("Mismatched clip controls or insufficient warm repeats")
    return scalar_reversal(paths, before, runs)


def compare_decode_stage(paths):
    """Only pageable decode transfers may change path between matching controls."""
    reports = [json.loads(p.read_text()) for p in paths]
    runs = [r.pop("runs") for r in reports]
    before, candidate, after = reports
    stage = candidate.pop("decode_stage", {})
    digest = stage.get("sha256", "")
    cpus = stage.get("cpus", [])
    if (before != after or before != candidate or "decode_stage" in before
            or before.get("continuation") != "scalar-layer-owner-v1" or len(before["prompts"]) != 1
            or len(runs[0]) < 7 or len({len(arm) for arm in runs}) != 1
            or stage.get("chunk_mib") != 1 or stage.get("pinned_mib") != 6
            or len(cpus) != 7 or any(type(c) is not int or not 0 <= c < 1024 for c in cpus)
            or len(set(cpus)) != 7 or not 0 <= before["expert_pinned_mib"] <= 61426
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Mismatched staging controls, budget or provenance")
    for rows in zip(*runs, strict=True):
        for phase in ("prefill_expert_tiers", "decode_expert_tiers"):
            arms = [row[phase] for row in rows]
            if any([entry["gpu"] for entry in arm] != [0, 1] for arm in arms):
                raise ValueError("Missing staging device")
            for left, trial, right in zip(*arms, strict=True):
                for key in ("expert_upload_bytes", "pinned_upload_bytes", "hits", "misses"):
                    if not 0 <= left[key] == trial[key] == right[key]:
                        raise ValueError("Different cache workload")
                pageable = trial["expert_upload_bytes"] - trial["pinned_upload_bytes"]
                counts = [t["staged_upload_bytes"] for t in (left, trial, right)]
                if (pageable < 0 or (phase == "decode_expert_tiers" and
                        (not pageable or counts != [0, pageable, 0])) or
                        (phase == "prefill_expert_tiers" and counts != [0, 0, 0])):
                    raise ValueError("Unexpected staged traffic")
    return scalar_reversal(paths, before, runs)


def compare_solo_stripe(paths):
    """Match controls while allowing placement, traffic and one extra DMA team."""
    reports = [json.loads(p.read_text()) for p in paths]
    runs = [r.pop("runs") for r in reports]
    before, candidate, after = reports
    local = before.get("decode_stage", {})
    stage = candidate.get("decode_stage", {})
    cpus = local.get("cpus", [])
    digest = stage.get("sha256", "")
    if (before != after or before.get("continuation") != "scalar-layer-owner-v1"
            or before.get("decode_eviction") != "local-prompt-sqrt-lfu7-match32-v1"
            or len(runs[0]) < 7 or len({len(arm) for arm in runs}) != 1
            or len(cpus) != 7 or stage.get("cpus", [])[:7] != cpus
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            or not 0 <= before["expert_pinned_mib"] <= 61420
            or dict(candidate, continuation="scalar-layer-owner-v1",
                    decode_eviction="local-prompt-sqrt-lfu7-match32-v1",
                    decode_stage=dict(stage, cpus=cpus, pinned_mib=6)) != before
            or candidate.get("continuation") != "scalar-stripe-v1"):
        raise ValueError("Mismatched solo stripe controls")
    if before.get("prompt_turnover"):
        return solo_rotation(paths)
    if len(before["prompts"]) != 1:
        raise ValueError("Expected one fixed prompt or distinct solo requests")
    return scalar_reversal(paths, before, runs)


def check_window_change(control, trial):
    # The native plan derives the expert tile directly from the window.
    for config, rows in ((control, 8192), (trial, 22016)):
        gemm = config.get("expert_gemm", {})
        if (config.pop("expert_window_rows", None) != rows or gemm.pop("tile_rows", None) != rows // 4
                or gemm.get("profile") != "lt-e2m1x4-128-1024col-cut128-nosplit-v1"):
            raise ValueError("Unexpected expert window or native GEMM tile")


def compare_solo_window(paths, *, prefetch=False, retention=False, rank_tail=False, recycle=False,
                        flash_group=False, backing=False, split_head=False, format_bands=False):
    """Allow only the requested change on matched solo prompt rotations."""
    control, trial = [json.loads(p.read_text()) for p in paths]
    before, after = control.pop("runs"), trial.pop("runs")
    if format_bands:
        if (any((prefetch, retention, rank_tail, recycle, flash_group, backing, split_head))
                or control.get("continuation") != "scalar-stripe-v1"
                or control.get("scan_recycle") != "reserve-only-v1"
                or not control.get("scan_rank_tail") or control.get("expert_pinned_mib") != 0
                or "scan_format_bands" in control or trial.pop("scan_format_bands", None) != "eight-by-format-v1"
                or [r["solo_remote"] for r in before] != [r["solo_remote"] for r in after]):
            raise ValueError("Expected only striped scan format bands")
    elif flash_group or backing or split_head:
        if (sum((prefetch, retention, rank_tail, recycle, flash_group, backing, split_head)) != 1
                or control.get("continuation") != "scalar-stripe-v1"
                or control.get("prefill_profile") != "native-nvfp4x4-f32-v1"
                or control.get("attention_profile") != "maya-flash-f16-f32kv-v1"
                or control.get("attention_tile") != 512):
            raise ValueError("Expected one native striped launch change")
        if split_head:
            old, new = control.get("cache", {}), trial.get("cache", {})
            if ("head_partition" in old or "head_on_first" in new
                    or old.pop("head_on_first", None) is not True
                    or new.pop("head_partition", None) != "vocabulary-100032-v1"):
                raise ValueError("Expected GPU 0 head to split vocabulary change")
        elif flash_group:
            if "flash_group" in control or trial.pop("flash_group", None) != 512:
                raise ValueError("Expected 128 to 512 flash grouping")
        else:
            if control.pop("expert_pinned_mib", None) != 0 or trial.pop("expert_pinned_mib", None) != 61420:
                raise ValueError("Expected 61420 MiB backing plus two 6 MiB staging teams")
            for runs, enabled in ((before, False), (after, True)):
                direct = [tier["pinned_upload_bytes"] for row in runs[1:]
                          for tier in row["prefill_expert_tiers"]]
                if any(direct) != enabled:
                    raise ValueError("Unexpected direct pinned prompt traffic")
        if [r.get("solo_remote") for r in before] != [r.get("solo_remote") for r in after]:
            raise ValueError("Launch change altered remote selections")
    elif recycle:
        if (prefetch or retention or rank_tail or "scan_recycle" in control
                or control.get("continuation") != "scalar-stripe-v1"
                or not control.get("scan_keep_rows")
                or trial.pop("scan_recycle", None) != "reserve-only-v1"):
            raise ValueError("Expected only striped prompt slot recycling")
        if [r.get("solo_remote") for r in before] != [r.get("solo_remote") for r in after]:
            raise ValueError("Prompt recycling changed remote selection counts")
    elif rank_tail:
        tail = trial.pop("scan_rank_tail", None)
        if (prefetch or retention or "scan_rank_tail" in control or type(tail) is not int
                or control.get("continuation") != "scalar-stripe-v1"
                or not 0 < trial.get("scan_keep_rows", 0) <= tail < trial["expert_window_rows"]
                or any(not tail < len(prompt) <= trial["expert_window_rows"] for prompt in trial["prompts"])):
            raise ValueError("Expected a shorter retention tail within one striped prompt pass")
    elif retention:
        if (prefetch or control.pop("scan_keep_rows", None) != 32 or trial.pop("scan_keep_rows", None) != 256):
            raise ValueError("Expected only the 32 to 256 retention change")
    elif prefetch:
        if ("prompt_prefetch" in control or "prefetch_min_rows" in control
                or trial.pop("prompt_prefetch", None) != "previous-window-yield-v1"
                or trial.pop("prefetch_min_rows", None) != 8192):
            raise ValueError("Expected bounded prompt prefetch")
    else:
        check_window_change(control, trial)
    if (control != trial or control.get("continuation") not in ("scalar-layer-owner-v1", "scalar-stripe-v1")
            or not control.get("decode_stage") or len(control["prompts"]) != 7):
        raise ValueError("Mismatched solo rotation controls")
    return solo_rotation(paths)


def solo_rotation(paths):
    """Call after checking the exact allowed configuration delta across arms."""
    panels = []
    baseline = None
    for path in paths:
        report = json.loads(path.read_text())
        summarize(path, solo_turnover=True)
        _, signatures = turnover_identity(report)
        if baseline is None:
            baseline = signatures
        if signatures != baseline or any(len(row[0]) != report["generate"] for row in signatures):
            raise ValueError("Incomplete or divergent solo rotation")
        runs = report["runs"]
        panel = {}
        for label, group, prompts in (("first", runs[:1], report["prompts"][:1]),
                                      ("fresh", runs[1:], report["prompts"][1:])):
            phase = solo_phase(group)
            phase["prefill_tps"] = sum(map(len, prompts)) / phase["prefill_s"]
            panel[label] = phase
        panels.append(panel)
    return panels


def completion_curve(runs):
    """Elapsed time to each emitted token, including prefill exactly once."""
    curves = [list(accumulate(row["decode_seconds"], initial=row["prefill_seconds"])) for row in runs]
    return [sum(col) / len(col) for col in zip(*curves, strict=True)]


def stable_lead(control, candidate):
    """First output count at which control stays strictly faster to the end."""
    last = max((i for i, (a, b) in enumerate(zip(control, candidate, strict=True), 1)
                if a >= b), default=0)
    return last + 1 if last < len(control) else None


def compare_solo_crossover(paths, *, matched=False):
    """Compare two complete striped launch recipes with a return control."""
    if len({(info.st_dev, info.st_ino) for info in (p.stat() for p in paths)}) != 3:
        raise ValueError("Expected distinct crossover reports")
    before, wide, after = [json.loads(p.read_text()) for p in paths]
    runs = [report.pop("runs") for report in (before, wide, after)]
    arms = [rows[1:] for rows in runs]
    if (before != after or before.get("continuation") != "scalar-stripe-v1"
            or before.get("prompt_prefetch") != "previous-window-yield-v1"
            or len(before["prompts"]) != 7 or before["generate"] != 512
            or len({len(prompt) for prompt in before["prompts"]}) != 1
            or before.get("scan_keep_rows") != 32):
        raise ValueError("Mismatched crossover profiles or output budgets")
    if matched:
        routes = [[r["solo_remote"] for r in rows] for rows in runs]
        if routes[0] != routes[1] or routes[0] != routes[2]:
            raise ValueError("Changed remote pick counts")
    else:
        if wide.get("scan_keep_rows") != 256:
            raise ValueError("Mismatched crossover profiles or output budgets")
        del before["scan_keep_rows"], wide["scan_keep_rows"]
        check_window_change(before, wide)
    if before != wide:
        raise ValueError("Unrelated crossover settings changed")
    panels = solo_rotation(paths)
    curves = [completion_curve(arm) for arm in arms]
    for panel, curve, arm in zip(panels, curves, arms, strict=True):
        panel["fresh"]["mean_elapsed_s"] = {n: curve[n-1] for n in (1, 128, 256, 384, 512)}
        panel["fresh"]["decode_quarters_tps"] = [
            sum(len(row["decode_seconds"][a:b]) for row in arm) /
            sum(sum(row["decode_seconds"][a:b]) for row in arm)
            for a, b in ((0, 127), (127, 255), (255, 383), (383, 511))]
    if matched:
        # Either build can occupy the center in a reversed panel.
        def both(a, b, c):
            return dict(center=stable_lead(b, list(map(min, a, c))),
                        outer=stable_lead(list(map(max, a, c)), b))

        return dict(panels=panels, mean=both(*curves),
                    per_request=[both(*(completion_curve([r]) for r in triple))
                                 for triple in zip(*arms, strict=True)])
    leads = [dict(mean=stable_lead(curves[i], curves[1]),
                  per_request=[stable_lead(completion_curve([r]), completion_curve([w]))
                               for r, w in zip(arms[i], arms[1], strict=True)])
             for i in (0, 2)]
    return dict(panels=panels, small_leads_from_output=leads)


def scalar_reversal(paths, before, runs):
    reference = runs[0][0]
    digest = reference.get("logits_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Invalid scalar logit digest")
    for arm in runs:
        for row in arm:
            if (len(row["tokens"]) != before["generate"] or not row.get("tc_picks")
                    or any(row[k] != reference[k] for k in
                           ("tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))):
                raise ValueError("Incomplete or divergent scalar prediction")
    panels = [summarize(path) for path in paths]
    result = {key: reversal([[r[key] for r in panel["runs"]] for panel in panels])
              for key in ("prefill", "decode", "wall_tps")}
    result["warm_itl_ms"] = [p["repeat_itl_ms"] for p in panels]
    return result


def reversal(arms):
    before, candidate, after = arms
    n = len(candidate) - 1
    ratios = []
    rng = random.Random(127)
    for control in (before, after):
        item = dict(ratio=median(candidate[1:]) / median(control[1:]))
        if n >= 6:
            samples = []
            for _ in range(10000):
                indices = rng.choices(range(1, n + 1), k=n)
                samples.append(median(candidate[i] for i in indices) / median(control[i] for i in indices))
            samples.sort()
            item["paired_bootstrap_95"] = [samples[250], samples[9749]]
        ratios.append(item)
    return dict(repeats=n, cold=[a[0] for a in arms], warm=[stats(a[1:]) for a in arms],
                comparisons=ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    inputs = cmd.add_parser("prepare")
    inputs.add_argument("model", type=Path)
    inputs.add_argument("out", type=Path)
    inputs.add_argument("suite", choices=["dev", "held", "corpus", "turnover", "affinity-holdout"])
    inputs.add_argument("length", type=int, choices=[128, 512, 2048, 4096, 8192, 16384, 21800, 32768])
    analyze = cmd.add_parser("summarize")
    analyze.add_argument("reports", nargs="+", type=Path)
    analyze.add_argument("--solo-turnover", action="store_true", help="Require a distinct prompt for every solo request")
    mixed = cmd.add_parser("compare-mixed")
    mixed.add_argument("directory", type=Path)
    mixed.add_argument("reference", type=Path)
    turnover = cmd.add_parser("compare-turnover")
    turnover.add_argument("directory", type=Path)
    turnover.add_argument("--joint", type=Path, help="Joint pass and matching scored control directory")
    turnover.add_argument("--leading", type=Path, help="Preceding scored control arm for a joint probe")
    clip = cmd.add_parser("compare-decode-clip")
    clip.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    stage = cmd.add_parser("compare-decode-stage")
    stage.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    stripe = cmd.add_parser("compare-solo-stripe")
    stripe.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    cross = cmd.add_parser("compare-solo-crossover")
    cross.add_argument("--matched", action="store_true",
                       help="Require identical settings and compare center against both outer processes")
    cross.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    window = cmd.add_parser("compare-solo-window")
    window.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    change = window.add_mutually_exclusive_group()
    change.add_argument("--format-bands", action="store_true", help="Compare scan retention bands")
    change.add_argument("--split-head", action="store_true", help="Split the scalar output vocabulary")
    change.add_argument("--flash-group", action="store_true", help="Group prompt attention into 512 rows")
    change.add_argument("--backing", action="store_true", help="Pin 61420 MiB of backing alongside staging")
    change.add_argument("--recycle", action="store_true", help="Compare prompt slot reuse margins")
    change.add_argument("--rank-tail", action="store_true", help="Compare full and recent prompt rankings")
    change.add_argument("--retention", action="store_true", help="Compare scan cutoffs of 32 and 256")
    change.add_argument("--prefetch", action="store_true", help="Hold window size fixed and enable yielding prefetch")
    pins = cmd.add_parser("compare-decode-pins")
    pins.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    admission = cmd.add_parser("compare-solo-admission")
    admission.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    peer = cmd.add_parser("compare-peer")
    peer.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    mtp = cmd.add_parser("compare-mtp")
    mtp.add_argument("reports", nargs=2, type=Path)
    mtp.add_argument("--uncached", type=Path)
    mtp.add_argument("--captured", type=Path, help="Cached full-score control for token-only verification")
    mtp.add_argument("--matched", nargs=2, type=Path, help="Staged striped scalar controls before and after MTP")
    mtp.add_argument("--separate", type=Path, help="Separate expert rows for the grouped target comparison")
    schedule = cmd.add_parser("compare-schedule")
    schedule.add_argument("--admission", action="store_true", help="Check LRU/frequency reset/LRU cohorts")
    schedule.add_argument("--quantum", action="store_true", help="Check mixed full/half/full chunk sizes")
    schedule.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    seeds = cmd.add_parser("compare-prefetch-turnover")
    seeds.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    compare = cmd.add_parser("compare-prefill")
    compare.add_argument("reports", nargs=3, type=Path, metavar="REPORT")
    compare.add_argument("--prompt-ep", choices=("parallel", "serial"))
    compare.add_argument("--prompt-prefetch", action="store_true")
    compare.add_argument("--wide-lt", action="store_true")
    compare.add_argument("--prefetch-next-mx", action="store_true")
    compare.add_argument("--prefetch-yield", action="store_true")
    compare.add_argument("--prompt-scan", action="store_true")
    compare.add_argument("--pin-after-mib", type=int)
    compare.add_argument("--resident-frames", action="store_true")
    compare.add_argument("--device-rows", action="store_true")
    compare.add_argument("--pin-mx", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.model, args.out, args.suite, args.length)
    elif args.action == "compare-mixed":
        print(json.dumps(compare_mixed(args.directory, args.reference)))
    elif args.action == "compare-turnover":
        print(json.dumps(compare_turnover(args.directory, args.joint, args.leading)))
    elif args.action == "compare-decode-clip":
        print(json.dumps(compare_decode_clip(args.reports), allow_nan=False))
    elif args.action == "compare-decode-stage":
        print(json.dumps(compare_decode_stage(args.reports), allow_nan=False))
    elif args.action == "compare-solo-stripe":
        print(json.dumps(compare_solo_stripe(args.reports), allow_nan=False))
    elif args.action == "compare-solo-crossover":
        print(json.dumps(compare_solo_crossover(args.reports, matched=args.matched), allow_nan=False))
    elif args.action == "compare-solo-window":
        print(json.dumps(compare_solo_window(args.reports, prefetch=args.prefetch, retention=args.retention,
                                             rank_tail=args.rank_tail, recycle=args.recycle,
                                             flash_group=args.flash_group, backing=args.backing,
                                             split_head=args.split_head, format_bands=args.format_bands), allow_nan=False))
    elif args.action == "compare-decode-pins":
        print(json.dumps(compare_decode_pins(*args.reports), allow_nan=False))
    elif args.action == "compare-solo-admission":
        print(json.dumps(compare_solo_cache(*args.reports, reset=True), allow_nan=False))
    elif args.action == "compare-peer":
        print(json.dumps(compare_peer(*args.reports)))
    elif args.action == "compare-mtp":
        print(json.dumps(compare_mtp(*args.reports, uncached=args.uncached, captured=args.captured,
                                     separate=args.separate, matched=args.matched)))
    elif args.action == "compare-schedule":
        print(json.dumps(compare_schedule(args.reports, quantum=args.quantum, admission=args.admission)))
    elif args.action == "compare-prefetch-turnover":
        print(json.dumps(compare_prefetch_turnover(args.reports), allow_nan=False))
    elif args.action == "compare-prefill":
        print(json.dumps(compare_prefill(args.reports, prompt_ep=args.prompt_ep, prompt_scan=args.prompt_scan,
                                         pin_after_mib=args.pin_after_mib, resident_frames=args.resident_frames,
                                         device_rows=args.device_rows, pin_mx=args.pin_mx,
                                         prompt_prefetch=args.prompt_prefetch, prefetch_yield=args.prefetch_yield,
                                         prefetch_next_mx=args.prefetch_next_mx, wide_lt=args.wide_lt)))
    else:
        for report in args.reports:
            print(json.dumps(summarize(report, solo_turnover=args.solo_turnover), allow_nan=False))
