#!/usr/bin/env python3
"""Compare causal expert promotion rules at the recorded end payload."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from replay_small_stages import RollingFrequency, WindowFrequency, account, pair_inputs, replay


BLOCK = 4 * 24  # Four pair dispatches, 24 layers per owner.


class RepeatFrequency(RollingFrequency):
    """Reward a bank only after two credited picks within the window."""

    def rank(self, key, count):
        return self.priors[key] if count < 2 else super().rank(key, count)


class ReuseRank(WindowFrequency):
    """Bucket experts by past demand at four-pair boundaries. Rank by next-block use."""

    def __init__(self, seeds, table, *, recency=True):
        self.recency = recency
        super().__init__(match_slots=True)
        self.seeds = seeds
        self.table = table
        self.last = {}
        self.count = Counter()
        self.block = 0

    def feature(self, key):
        age = self.block - self.last[key] if key in self.last else 0
        return (self.seeds.get(key, 0), self.count[key].bit_length(), age.bit_length())

    def observe(self, key):
        self.last[key] = self.block
        self.count[key] += 1

    def score(self, key):
        prior, count, age = self.feature(key)
        used, trials = self.table.get((prior, count, age), (0, 0))
        # Smooth sparse observations towards their count and prompt bucket.
        hits, total = self.table.get((prior, count, None), self.table.get((prior, None, None), (1, 8)))
        if not self.recency:
            return round(31 * hits / total)
        return round(31 * (used + 32 * hits / total) / (trials + 32))

    def refresh(self, index, order):
        if index % BLOCK:
            return
        self.block = index // BLOCK
        for queue in self.queues:
            queue.clear()
        for key in order:
            value = self.score(key)
            self.scores[key] = value
            self.queues[value][key] = None

    def touch(self, key, entries, prompt):
        if key not in self.last or self.last[key] != self.block:
            self.scores[key] = self.score(key)
        self.observe(key)
        q = self.queues[self.scores[key]]
        q[key] = None
        q.move_to_end(key)


def train(stage, seeds, gpu):
    table = defaultdict(lambda: [0, 0])
    state = ReuseRank(seeds, table)
    keys = [(l, e) for l in range(24 * gpu, 24 * (gpu + 1)) for e in range(384)]
    for i in range(0, len(stage["visits"]) - BLOCK + 1, BLOCK):
        state.block = i // BLOCK
        picks = [(l, e) for l, row, _ in stage["visits"][i:i+BLOCK] for e in row]
        wanted = set(picks)
        for key in keys:
            prior, count, age = state.feature(key)
            for bucket in ((prior, count, age), (prior, count, None), (prior, None, None)):
                table[bucket][0] += key in wanted
                table[bucket][1] += 1
        for key in picks:
            state.observe(key)
    return dict(table)


def measure(directory):
    panel = json.loads((directory / "protected/pair8192/interleaved.json").read_text())
    steps = panel["generate"] - 1
    if panel["tc_interleave"] != "stage-pairs" or steps != 127:
        raise ValueError("Expected paired 128-output panel")
    tables = []
    width = len(panel["runs"][0]["lanes"])
    prompts = panel["prompts"]
    if (len(prompts) != width * len(panel["runs"]) or
            len(set(map(tuple, prompts))) != len(prompts)):
        raise ValueError("Expected distinct prompt IDs")
    for i, run in enumerate(panel["runs"]):
        trace = json.loads((directory / f"routes{i}.json").read_text())
        pairs, _, seeds = pair_inputs(trace, run, steps)
        transitions = 2 * pairs * steps
        if 2 * pairs != width or width not in (4, 8):
            raise ValueError("Unexpected width")
        result = dict(width=width, run=i, transitions=transitions, stages=[])
        for gpu, stage in enumerate(trace["gpus"]):
            observed = account(stage, gpu, run["decode_expert_tiers"][gpu], transitions)
            if i == 0:
                tables.append(train(stage, seeds[gpu], gpu))
            row = dict(observed=observed["uploaded"], floor=observed["fixed_floor"])
            for name, options in [
                ("counts", dict(ranking=ReuseRank(seeds[gpu], tables[gpu], recency=False))),
                ("rank", dict(ranking=ReuseRank(seeds[gpu], tables[gpu]))),
                ("control", {}), ("rolling", dict(rolling=True)),
                ("repeat", dict(ranking=RepeatFrequency(match_slots=True))),
                ("unique", dict(rolling=True, unique=True)),
                ("both", dict(ranking=RepeatFrequency(match_slots=True), unique=True)),
            ]:
                row[name] = replay(stage, seeds[gpu], **options)
                if row[name]["upload"] < row["floor"]:
                    raise ValueError("Impossible traffic below fixed capacity floor")
            result["stages"].append(row)
        if i:
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for result in measure(parser.parse_args().directory):
        print(json.dumps(result), flush=True)
