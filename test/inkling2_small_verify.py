"""Small greedy MTP verification with a serial oracle and bounded temporal blocks."""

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


def grouped(anchor, limit, eos, width, evaluate, commit, propose):
    """Only accepted proposals, a correction or a bonus become visible."""
    tokens, blocks = [anchor], []
    while len(tokens) < limit and tokens[-1] not in eos:
        start = monotonic()
        candidates = propose(tokens[-1])
        if len(candidates) != 7:
            raise ValueError("Expected seven draft tokens")
        count = min(width, limit - len(tokens))
        block = dict(proposals=candidates, accepted=0, correction=None,
                     seconds=monotonic() - start, rows=count)
        outputs = evaluate([tokens[-1], *candidates[:count - 1]])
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
        tokens.extend(outputs[:retained])
        block["discarded"] = count - retained
        blocks.append(block)
    return tokens, blocks


def qualify(args, library, loader, profile, token_step):
    from inkling2_small_cuda_draft import HIDDEN, proposer
    from inkling2_small_mtp import MTP_SHA256, PIN

    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    width = getattr(args, "target_width", 1)
    runs = []
    with proposer(args.model, loader.shards, args.verify_mtp) as predict:
        for i in range(args.repeat):
            prompt = (args.alternate_prompt_ids if i % 2 and args.alternate_prompt_ids
                      else args.prompt_ids)
            capacity = len(prompt) + args.generate
            expected = None
            for mode in ("control", "verify", "repeat"):
                taps = (C.c_float * (capacity * 8 * HIDDEN))() if mode == "verify" else None
                digest = hashlib.sha256()
                with (loader.lane(library, capacity, profile, args.layer_cut) as lane,
                      token_step(args, library, loader, lane, taps=taps, inspect=digest.update) as step):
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

                    def propose(anchor):
                        _, _, ids = predict(positions, taps, anchor)
                        if positions == len(prompt) and i < 2:
                            # Retain exactly one full prompt per case for independent replay.
                            (args.output / f"prompt-{i}.f32").write_bytes(
                                memoryview(taps).cast("B")[:positions * 8 * HIDDEN * 4])
                        return ids

                    start = monotonic()
                    for token in prompt[:-1]:
                        step(token, False)
                        positions += 1
                    anchor = advance(prompt[-1])
                    ready = monotonic()
                    if taps is not None and width > 1:
                        seal(positions, positions, 0)
                        tokens, blocks = grouped(anchor, args.generate, eos, width,
                                                 evaluate, commit, propose)
                    elif taps is not None:
                        tokens, blocks = verify(anchor, args.generate, eos, advance, propose)
                    else:
                        tokens, blocks = [anchor], []
                        while len(tokens) < args.generate and tokens[-1] not in eos:
                            tokens.append(advance(tokens[-1]))
                    elapsed = monotonic() - ready
                    observed = (tokens, digest.hexdigest())
                    if positions != len(prompt) + len(tokens) - 1:
                        raise RuntimeError("Unexpected target position")
                    if expected is not None and observed != expected:
                        raise RuntimeError(f"Target drift in {mode} run {i}")
                    expected = observed
                    runs.append(dict(case=i, mode=mode, prompt=prompt, tokens=tokens, blocks=blocks,
                                     logits_sha256=observed[1], prefill=ready-start, decode=elapsed))
                    print(i, mode, len(tokens), sum(b["accepted"] for b in blocks),
                          len(blocks), round(elapsed, 3), flush=True)
    (args.output / "verification.json").write_text(json.dumps(
        dict(target_width=width, target=PIN["revision"], mtp=MTP_SHA256,
             refill_group=args.refill_group, runs=runs), indent=2) + "\n")
