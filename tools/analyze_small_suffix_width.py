"""Price a wider causal lookup verifier against actual striped scalar and pair times."""
import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_small_suffix import Suffix
from compare_small_suffix import compare
from analyze_small_pair_uploads import fill_causes, resident_bytes


def proposals(prompt, tokens, width):
    """Continue the latest matching four IDs, repeating overlaps periodically."""
    if width not in (2, 4):
        raise ValueError("Expected two or four temporal rows")
    index = Suffix(4, 8192)
    for token in prompt[-8192:]:
        index.push(token)
    for token in tokens[:-1]:
        index.push(token)
        if index.predict() is None:
            yield ()
            continue
        end = len(index.history)
        first = index.last[tuple(index.history[-index.length:])]
        yield tuple(index.history[first + i % (end-first)] for i in range(width-1))


def schedule(prompt, tokens, gaps, width):
    if len(tokens) != len(gaps)+1:
        raise ValueError("Missing scalar times")
    events = []
    cost = Counter()
    end = 0
    for pos, guesses in enumerate(proposals(prompt, tokens, width)):
        if pos < end:
            continue
        if not guesses or pos + width > len(gaps):
            events.append([-1, 1])
            cost["scalar_s"] += gaps[pos]
            end = pos+1
            continue
        advanced = 1
        for offset, guess in enumerate(guesses, 1):
            if tokens[pos+offset] != guess:
                break
            advanced += 1
        events.append([guesses[0], advanced])
        cost["checks"] += 1
        cost[f"advance{advanced}"] += 1
        cost["useful"] += advanced
        end = pos + advanced
    cost["steps"] = end
    return events, cost


def footprint(events, routes):
    """Only price fully accepted blocks. Rejected draft routes are unknown."""
    pos = 0
    totals = Counter()
    for guess, advance in events:
        if guess >= 0 and advance == 4:
            for layer in range(48):
                i = 48*pos+layer
                rows = [set(routes[i+j*48][1]) for j in range(4)]
                size = resident_bytes(layer)
                first, second = rows[0] | rows[1], rows[2] | rows[3]
                totals.update(two_pairs=size*(len(first)+len(second)),
                              grouped=size*len(first | second),
                              incremental=size*len(second-first),
                              serial=size*sum(map(len, rows)))
        pos += advance
    if len(routes) != pos*48:
        raise ValueError("Incomplete scalar routes")
    return totals


def analyze(reference, pair, capture):
    verified = compare(reference, pair)
    if verified["policy"] != "suffix4-stripe-v1":
        raise ValueError("Expected fixed two-row control")
    base, trial = [json.loads(p.read_text()) for p in (reference, pair)]
    timing = verified["fresh"]
    recorded = json.loads((capture / "generation.json").read_text())
    if (any(recorded[k] != base[k] for k in ("checkpoint", "revision", "sha256", "prompts"))
            or len(recorded["runs"]) != len(base["runs"])):
        raise ValueError("Mismatched route capture")
    totals = Counter()
    banks = Counter()
    for i, (prompt, x, y) in enumerate(zip(base["prompts"], base["runs"], trial["runs"], strict=True)):
        inputs = prompt, x["tokens"], x["decode_seconds"]
        if schedule(*inputs, 2)[0] != y["suffix_events"]:
            raise ValueError("Pair schedule differs")
        events, row = schedule(*inputs, 4)
        control = recorded["runs"][i]
        if any(control[k] != x[k] for k in ("tokens", "logits_sha256", "prefill_logits_sha256")):
            raise ValueError("Mismatched scalar outputs")
        trace = json.loads((capture / f"continuation-{i}.json").read_text())
        fill_causes(trace, row["steps"], control["decode_expert_tiers"], solo=True)
        if i:
            totals.update(row)
            banks.update(footprint(events, trace["routes"]))
    checks = totals["checks"]
    if not checks or totals["steps"] != timing["transitions"]:
        raise ValueError("Incomplete panel or no four-row checks")
    budgets = {k: 1000*(s-totals["scalar_s"])/checks for k, s in (
        ("scalar", timing["scalar_s"]), ("pair", timing["trial_s"]),
        ("40", totals["steps"]/40), ("50", totals["steps"]/50))}
    if not totals["advance4"]:
        raise ValueError("No complete blocks")
    return dict(full_block_mib={k: v / totals["advance4"] / 2**20 for k, v in banks.items()},
                totals=totals, useful_per_check=totals["useful"]/checks,
                pair_ms=timing["mean_check_ms"], budget_ms=budgets,
                marginal_ms_per_row=(budgets["pair"]-timing["mean_check_ms"])/2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.reference, args.pair, args.capture), indent=2, allow_nan=False))
