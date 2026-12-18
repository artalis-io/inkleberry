"""Small greedy MTP verification with a serial oracle and bounded temporal blocks."""

from collections import Counter
from contextlib import ExitStack, nullcontext
import ctypes as C
import hashlib
import json
from time import monotonic


def verify(anchor, limit, eos, advance, propose):
    """The last emitted token is the next input. Discard a rejected suffix in full."""
    tokens, blocks = [anchor], []
    while len(tokens) < limit and tokens[-1] not in eos:
        start = monotonic()
        candidates = propose(tokens[-1])
        if len(candidates) != 7:
            raise ValueError("Expected seven draft tokens")
        block = dict(proposals=candidates, accepted=0, correction=None,
                     seconds=monotonic() - start)
        blocks.append(block)
        for candidate in candidates:
            actual = advance(tokens[-1])
            tokens.append(actual)
            if actual != candidate:
                block["correction"] = actual
                break
            block["accepted"] += 1
            if len(tokens) == limit or actual in eos:
                break
        else:
            # All seven agreed. The target prediction following the last one
            # anchors the next block, exactly as after a correction.
            tokens.append(advance(tokens[-1]))
    return tokens, blocks


def grouped(anchor, limit, eos, width, evaluate, commit, propose, *, prefix=False, caches=()):
    """Only accepted proposals, a correction or a bonus become visible."""
    tokens, blocks = [anchor], []
    while len(tokens) < limit and tokens[-1] not in eos:
        start = monotonic()
        count = min(width, limit - len(tokens))
        needed = count - 1 if prefix else 7
        if not needed:
            candidates = []  # Only the target bonus fits.
        elif prefix:
            candidates = propose(tokens[-1], needed)
        else:
            candidates = propose(tokens[-1])
        if len(candidates) != needed:
            raise ValueError(f"Expected {needed} draft tokens")
        block = dict(proposals=candidates, accepted=0, correction=None,
                     seconds=monotonic() - start, rows=count)
        before = [c.uploaded for c in caches]
        target_start = monotonic()
        outputs = evaluate([tokens[-1], *candidates[:count - 1]])
        evaluated = monotonic()
        if len(outputs) != count:
            raise RuntimeError("Incomplete target block")
        for i, actual in enumerate(outputs):
            if i == count - 1:
                break  # bonus or budget tail
            if actual != candidates[i]:
                block["correction"] = actual
                break
            block["accepted"] += 1
            if actual in eos:
                break
        retained = i + 1
        commit(count, retained)
        block.update(target_seconds=evaluated - target_start, commit_seconds=monotonic() - evaluated,
                     upload_bytes=[c.uploaded - n for c, n in zip(caches, before)])
        tokens.extend(outputs[:retained])
        block["discarded"] = count - retained
        blocks.append(block)
    return tokens, blocks


def prefill(step, prompt, width):
    for start in range(0, len(prompt) - 1, width):
        end = min(start + width, len(prompt) - 1)
        step(prompt[start] if width == 1 else prompt[start:end], False)


def first_token(step, prompt, width, group_last=False):
    if group_last and width > 1 and (len(prompt) - 1) % width:
        start = (len(prompt) - 1) // width * width
        for i in range(0, start, width):
            step(prompt[i:i + width], False)
        return step(prompt[start:], True)
    prefill(step, prompt, width)
    return step(prompt[-1], True)


def cache_settings(args):
    fields = ("expert_ram_mib", "expert_vram_mib", "second_vram_mib", "reserve_vram_mib",
              "pin_after_mib", "slot_window", "protected_percent", "prefer_pinned_victim",
              "resident_group", "cuda_gpu", "second_gpu")
    settings = {name: getattr(args, name) for name in fields}
    if getattr(args, "no_peer_access", False):
        settings["no_peer_access"] = True
    if getattr(args, "split_head", False):
        settings["head_partition"] = "vocabulary-100032-v1"
    if getattr(args, "head_on_first", False):
        settings["head_on_first"] = True
    if getattr(args, "pin_decode", False):
        settings["pin_decode"] = True
    if getattr(args, "pin_layers", ()):
        settings["pin_layers"] = sorted(set(args.pin_layers))
    if getattr(args, "prompt_last", False):
        settings["prompt_last"] = True
    if getattr(args, "prompt_post", False):
        settings["prompt_post"] = True
    if getattr(args, "resident_constants", False):
        settings["resident_constants"] = True
    if getattr(args, "attention_post", False):
        settings["attention_post"] = True
    if getattr(args, "decode_overlap", False):
        settings["decode_overlap"] = True
    if getattr(args, "decode_post", False):
        settings["decode_post"] = True
    if getattr(args, "prompt_reads", False):
        settings["prompt_reads"] = True
        if getattr(args, "prompt_read_depth", 1) != 1:
            settings["prompt_read_depth"] = args.prompt_read_depth
    if getattr(args, "lazy_pages", False):
        settings["lazy_pages"] = True
    if getattr(args, "retain_dense", False):
        settings["retain_dense"] = True
    settings["prompt_moe"] = getattr(args, "prompt_moe", False)
    if getattr(args, "prompt_reuse", 1) != 1:
        settings["prompt_reuse"] = args.prompt_reuse
    if getattr(args, "frequency_cache", False):
        settings["frequency_cache"] = True
        if getattr(args, "frequency_reset", False):
            settings["frequency_reset"] = True
        if getattr(args, "frequency_mru", False):
            settings["frequency_mru"] = True
        if getattr(args, "frequency_rows", 0):
            settings["frequency_rows"] = args.frequency_rows
        if getattr(args, "frequency_prefill_only", False):
            settings["frequency_prefill_only"] = True
    if getattr(args, "prompt_overlap", False):
        settings["prompt_overlap"] = True
    return settings


def greedy_reference(args, native=None):
    """Match the independent greedy panel before loading the draft or timing any requests."""
    from inkling2_small_reference import PROVENANCE

    report = json.loads(args.mtp_reference.read_text())
    settings = ("prompts", "layer_cut", "prefill_width", "profile", "generate",
                "resident_dense", "resident_router", "device_route", "device_head",
                "refill_group", "expert_lookahead", "reuse_slots", "expert_pinned_mib")
    if (any(report.get(k) != v for k, v in PROVENANCE.items())
            or any(report.get(k) != getattr(args, k) for k in settings)
            or report.get("cache") != cache_settings(args)
            or len(report.get("runs", [])) != args.repeat):
        raise ValueError("Mismatched greedy reference")
    if bool(native) != ("prefill_profile" in report) or any(
            report.get(k) != v for k, v in (native or {}).items()):
        raise ValueError("Mismatched prefill profile")
    expected = []
    for run in report["runs"]:
        digest = run.get("logits_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Missing or malformed greedy logit digest")
        expected.append((run["tokens"], digest))
    return expected


def qualify(args, library, loader, profile, token_step, caches=(), *, native=None, stage=None, trace=None):
    from inkling2_small_cuda_draft import HIDDEN, proposer
    from inkling2_small_mtp import MTP_SHA256, PIN

    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    width = getattr(args, "target_width", 1)
    compare = getattr(args, "compare_dense", False)
    chunk = getattr(args, "prefill_width", 1)
    compare_draft = getattr(args, "compare_draft", False)
    reference = greedy_reference(args, native) if getattr(args, "mtp_reference", None) else None
    modes = ("verify",) if reference else ("control", "verify", "repeat")
    if compare or compare_draft:
        candidate = "dense" if compare else "prefix"
        modes = ("control", "prime", "verify", candidate, "verify-repeat", "repeat")
    runs = []
    reuse = getattr(args, "draft_reuse", False)
    token_only = getattr(args, "draft_token_only", False)
    striped = getattr(args, "verify_striped", False)
    frequency = getattr(args, "verify_frequency", False)
    with proposer(args.model, loader.shards, args.verify_mtp, reuse=reuse, token_only=token_only) as predict:
        for i in range(args.repeat):
            prompt = args.prompts[i % len(args.prompts)] if reference else (
                args.alternate_prompt_ids if i % 2 and args.alternate_prompt_ids else args.prompt_ids)
            capacity = len(prompt) + args.generate
            expected = reference[i] if reference else None
            proposals = None
            for mode in modes:
                trial = mode not in ("control", "repeat")
                taps = (C.c_float * (capacity * 8 * HIDDEN))() if trial else None
                dense = mode == "dense" or (trial and not compare and chunk > 1)
                prefix = mode == "prefix" or (trial and getattr(args, "draft_prefix", False))
                digest = hashlib.sha256()
                with (loader.lane(library, capacity, profile, args.layer_cut) as lane,
                      token_step(args, library, loader, lane, taps=taps, inspect=digest.update,
                                 dense_rows=dense) as step):
                    positions = 0
                    if taps is not None and width > 1:
                        step, evaluate, seal = step

                    def commit(count, retained):
                        nonlocal positions
                        seal(positions + count, positions + retained, retained)
                        positions += retained

                    def advance(token):
                        nonlocal positions
                        value = step(token, True)
                        positions += 1
                        return value

                    def propose(anchor, count=7):
                        _, _, ids = predict(positions, taps, anchor, count)
                        if not reference and positions == len(prompt) and i < 2 and mode == "verify":
                            # Retain exactly one full prompt per case for independent replay.
                            (args.output / f"prompt-{i}.f32").write_bytes(
                                memoryview(taps).cast("B")[:positions * 8 * HIDDEN * 4])
                        return ids

                    if trace or frequency:
                        loader.prompt_demand = [Counter() for _ in range(48)]
                    pins = [c.pinned_uploads for c in caches]
                    initial = [c.uploaded for c in caches]
                    if native:
                        picks = [c.report()["prompt_tiles"]["tc_picks"] for c in caches]
                        calls = loader.handoff.calls
                    start = monotonic()
                    with loader.expert_ram.pageable_prompt() if getattr(args, "pin_decode", False) else nullcontext():
                        anchor = first_token(step, prompt, chunk if trial else 1,
                                             dense and getattr(args, "prompt_last", False))
                    positions = len(prompt)
                    ready = monotonic()
                    evidence = {}
                    if native:
                        counts = [c.report()["prompt_tiles"]["tc_picks"] - n for c, n in zip(caches, picks)]
                        if sum(counts) != 48 * len(prompt) * 8 or loader.handoff.calls != calls:
                            raise RuntimeError("Incomplete native MTP prefill")
                        evidence = dict(prefill_logits_sha256=digest.hexdigest(), tc_picks=counts)
                        if striped:
                            loader.remote_picks = loader.parallel_refills = 0
                        else:
                            for c in caches:
                                c.prefer_decode_layers(args.layer_cut)
                    ready_pins = [c.pinned_uploads for c in caches]
                    if stage:
                        staged = [c.staged_bytes for c in caches]
                    before = [c.uploaded for c in caches]
                    if taps is not None and width > 1:
                        seal(positions, positions, 0)
                        with ExitStack() as decode:
                            if trace:
                                decode.enter_context(trace(loader, caches, args.output / f"routes-{i}.json"))
                            if frequency:
                                from inkling2_small_tc_pair import rank_prompt
                                for cache in caches:
                                    rank_prompt(cache.entries, loader.prompt_demand)
                                    decode.enter_context(cache.prompt_frequency(loader.prompt_demand, match_slots=True))
                            tokens, blocks = grouped(anchor, args.generate, eos, width,
                                                     evaluate, commit, propose, prefix=prefix, caches=caches)
                    elif taps is not None:
                        tokens, blocks = verify(anchor, args.generate, eos, advance, propose)
                    else:
                        tokens, blocks = [anchor], []
                        while len(tokens) < args.generate and tokens[-1] not in eos:
                            tokens.append(advance(tokens[-1]))
                    elapsed = monotonic() - ready
                    if getattr(loader, "handoff", None):
                        loader.handoff.verify()
                    observed = (tokens, digest.hexdigest())
                    if positions != len(prompt) + len(tokens) - 1:
                        raise RuntimeError("Unexpected target position")
                    if expected is not None and observed != expected:
                        raise RuntimeError(f"Target drift in {mode} run {i}")
                    expected = observed
                    if trial:
                        draft = [b["proposals"] for b in blocks]
                        if proposals is None:
                            proposals = draft
                        elif len(draft) != len(proposals) or any(
                                ids != ref[:len(ids)] for ids, ref in zip(draft, proposals)):
                            raise RuntimeError(f"Draft drift in {mode} run {i}")
                    uploads = [c.uploaded - n for c, n in zip(caches, before)]
                    if stage:
                        transferred = [c.staged_bytes - n for c, n in zip(caches, staged, strict=True)]
                        if transferred != uploads:
                            raise RuntimeError("Incomplete staged verifier transfer")
                        evidence["decode_staged_bytes"] = transferred
                    if striped:
                        evidence.update(remote_picks=loader.remote_picks, parallel_refills=loader.parallel_refills)
                    runs.append(dict(**evidence, case=i, mode=mode, prompt=prompt, tokens=tokens, blocks=blocks,
                                     dense_rows=dense, draft_prefix=prefix, decode_upload_bytes=uploads,
                                     decode_pinned_bytes=[c.pinned_uploads - n for c, n in zip(caches, ready_pins)],
                                     prefill_pinned_bytes=[b - a for a, b in zip(pins, ready_pins)],
                                     prefill_upload_bytes=[b - a for a, b in zip(initial, before)],
                                     logits_sha256=observed[1], prefill=ready-start, decode=elapsed))
                    print(i, mode, len(tokens), sum(b["accepted"] for b in blocks),
                          len(blocks), round(elapsed, 3), flush=True)
    name = "verification-trace.json" if trace else "verification.json"
    (args.output / name).write_text(json.dumps(
        dict(**({"diagnostic": "mtp-routes-v1"} if trace else {}),
             **({"native_target": native} if native else {}),
             **({"target_eviction": "stripe-prompt-sqrt-lfu7-match32-v1"} if frequency else {}),
             **({"target_stage": stage} if stage else {}), target_width=width,
             prefill_width=chunk, target=PIN["revision"], mtp=MTP_SHA256,
             **({"pin_decode": True} if getattr(args, "pin_decode", False) else {}),
             **({"target_experts": "temporal-stripe-keep4-v1" if striped else "temporal-pair-v1"}
                if getattr(args, "verify_grouped", False) else {}),
             **({"draft_pick": "device-first-max-v1"} if token_only else {}),
             **({"draft_history": "committed-tiles8-v1"} if reuse else {}),
             no_peer_access=getattr(args, "no_peer_access", False),
             prompt_last=getattr(args, "prompt_last", False),
             prompt_post=getattr(args, "prompt_post", False),
             resident_constants=getattr(args, "resident_constants", False),
             attention_post=getattr(args, "attention_post", False),
             decode_overlap=getattr(args, "decode_overlap", False),
             decode_post=getattr(args, "decode_post", False),
             prompt_read_depth=getattr(args, "prompt_read_depth", 1),
             lazy_pages=getattr(args, "lazy_pages", False),
             prompt_reads=getattr(args, "prompt_reads", False),
             retain_dense=getattr(args, "retain_dense", False), prompt_reuse=getattr(args, "prompt_reuse", 1),
             frequency_mru=getattr(args, "frequency_mru", False),
             frequency_rows=getattr(args, "frequency_rows", 0),
             frequency_cache=getattr(args, "frequency_cache", False),
             frequency_prefill_only=getattr(args, "frequency_prefill_only", False),
             independent_greedy=reference is not None, prompt_overlap=getattr(args, "prompt_overlap", False),
             refill_group=args.refill_group, runs=runs), indent=2) + "\n")
