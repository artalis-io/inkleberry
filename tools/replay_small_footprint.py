#!/usr/bin/env python3
"""Price hypothetical scratch lifetimes against fixed, measured Small pair routes."""
import argparse
import json
from pathlib import Path

from replay_small_repeat import ReuseRank, train
from replay_small_stages import account, pair_inputs, replay

MIB = 1 << 20


def credits(width, positions):
    """Cumulative per-owner upper estimates. Never change live allocations."""
    if width not in (4, 8) or positions != 8320:
        raise ValueError("Expected 8K plus 128 outputs")
    # Compact PASS_8K prompt_work on the trace build. Keep 16 rows for
    # pair decode (two inputs and sixteen picks), plus the entire TC matrix.
    def prompt(rows):
        return rows * (4*4608 + 4*384 + 68 + 8*4 + 4*4608 + 8*4608*4 + 2*4608)

    expert = prompt(8192) - prompt(16)
    # Share all three temporaries across serial pairs, keeping two full sets.
    scratch = 4 * (512 * 29520 + 128 * 48 * positions)
    shared = (width - 2) * (scratch + 60*MIB)
    # Idealized ring after prefill. Keep four global layers unmodified.
    local = width * 20 * (2560 - 1024) * 2 * 1024 * 4
    return dict(control=0, expert=expert, shared=expert+shared, ring=expert+shared+local)


def measure(directory):
    panel = json.loads((directory / "protected/pair8192/interleaved.json").read_text())
    width = len(panel["runs"][0]["lanes"])
    prompts = panel["prompts"]
    if (panel["tc_interleave"] != "stage-pairs" or panel["generate"] != 128
            or len(prompts) != width * len(panel["runs"]) or len(set(map(tuple, prompts))) != len(prompts)
            or any(len(p) != 8192 for p in prompts[width:])):
        raise ValueError("Expected distinct paired prompts and complete measured windows")
    limits = [panel["cache"][k] * MIB for k in ("expert_vram_mib", "second_vram_mib")]
    tables = []
    for i, run in enumerate(panel["runs"]):
        trace = json.loads((directory / f"routes{i}.json").read_text())
        pairs, _, seeds = pair_inputs(trace, run, 127)
        if pairs * 2 != width or any(len(lane["tokens"]) != 128 for lane in run["lanes"]):
            raise ValueError("Incomplete paired decode")
        for gpu, stage in enumerate(trace["gpus"]):
            account(stage, gpu, run["decode_expert_tiers"][gpu], width*127, capacity=limits[gpu])
            if i == 0:
                tables.append(train(stage, seeds[gpu], gpu))
                continue
            for name, credit in credits(width, 8320).items():
                budget = min(limits[gpu], stage["final"] + credit)
                arm = dict(stage, final=budget)
                prior = seeds[gpu]
                rank = ReuseRank(prior, tables[gpu])
                yield dict(width=width, run=i, gpu=gpu, arm=name, extra=budget-stage["final"],
                           transitions=width*127, driver=replay(arm, prior),
                           learned=replay(arm, prior, ranking=rank))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for result in measure(parser.parse_args().directory):
        print(json.dumps(result), flush=True)
