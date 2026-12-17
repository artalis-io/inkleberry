"""Diagnostic only. Supply future expert IDs before timing each real striped step."""

from collections import defaultdict
from contextvars import ContextVar
import json
from time import monotonic_ns
from types import SimpleNamespace


COUNTS = dict(attention=48, convolution=96, layer=48, handoff=2, head=1, greedy=1, embedding=1)
_current = ContextVar("resident_pair", default=None)


def timed(name):
    """Time synchronous, disjoint callbacks on the execution owner only."""
    def decorate(fn):
        def measure(*args):
            spans = _current.get()
            if spans is None:
                return fn(*args)
            start = monotonic_ns()
            result = fn(*args)
            spans[name].append(monotonic_ns() - start)
            return result
        return measure
    return decorate


class ResidentPair:
    def __init__(self, path, steps, owner, caches, refill, paired):
        trace = json.loads(path.read_text())
        self.routes = trace["routes"]
        if (trace.get("width") != 2 or not trace.get("striped") or len(self.routes) != 48 * steps
                or steps <= 0 or len(caches) != 2 or owner.expert_ram is None):
            raise ValueError("Expected a complete striped pair with RAM backing")
        for i, (layer, ids, *_) in enumerate(self.routes):
            if (type(layer) is not int or layer != i % 48 or len(ids) != 16
                    or any(type(e) is not int or not 0 <= e < 384 for e in ids)
                    or any(len(set(row)) != 8 for row in (ids[:8], ids[8:]))):
                raise ValueError("Invalid recorded pair selection")
        self.owner = owner
        self.caches = caches
        self.paired = paired
        self.samples = []
        self.breakdown = []

        def resolve(layer, expert, views):
            # Outside the layer loop. Use the same RAM cache and immutable
            # checkpoint metadata without changing the loader's current layer.
            banks = owner.expert_extents(layer, expert)
            owner.expert_views(banks, views, owner.expert_ram.banks((layer, expert), banks))

        self.source = SimpleNamespace(expert=resolve, expert_ram=owner.expert_ram, decode_stage=refill)

    def __call__(self, left, right):
        start = monotonic_ns()
        index = 48 * len(self.samples)
        rows = self.routes[index:index+48]
        if len(rows) != 48:
            raise ValueError("Missing recorded step")
        held = {(layer, e) for layer, ids, *_ in rows for e in ids}
        for layer, ids, *_ in rows:
            for e in ids:
                cache = self.caches[e % 2]
                if (layer, e) not in cache.entries:
                    cache.access(self.source, layer, e, held=held)
        if any((l, e) not in self.caches[e % 2].entries for l, e in held):
            raise RuntimeError("Incomplete oracle preparation")
        hits = sum(c.hits for c in self.caches)
        misses = sum(c.misses for c in self.caches)
        spans = self.owner.resident_spans = []
        self.owner.resident_routes = rows
        callbacks = defaultdict(list)
        token = _current.set(callbacks)
        try:
            ready = monotonic_ns()
            output = self.paired(left, right)
            end = monotonic_ns()
        finally:
            _current.reset(token)
            del self.owner.resident_routes, self.owner.resident_spans
        if sum(c.misses for c in self.caches) != misses or sum(c.hits for c in self.caches) != hits + 48*16:
            raise RuntimeError("Expected only resident pair accesses")
        if len(spans) != 48 or not 0 < sum(spans) < end - ready:
            raise RuntimeError("Incomplete resident callback timing")
        if {k: len(v) for k, v in callbacks.items()} != COUNTS:
            raise RuntimeError("Incomplete paired forward callbacks")
        self.breakdown.append({k: sum(v) for k, v in callbacks.items()})
        self.samples.append((ready - start, end - ready, sum(spans)))
        return output


def summarize(panel, reference):
    """Check all lane outputs against a previously qualified trace."""
    def settings(data):
        return {k: v for k, v in data.items() if k not in ("runs", "diagnostic")}

    if (panel.get("diagnostic") != "future-picks-v1" or "diagnostic" in reference
            or settings(panel) != settings(reference) or panel["tc_interleave"] != "stripe"
            or not panel["runs"] or len(panel["runs"]) != len(reference["runs"])):
        raise ValueError("Mismatched resident controls")
    results = []
    for trial, control in zip(panel["runs"], reference["runs"], strict=True):
        samples = trial["oracle_ns"]
        if (not control.get("continuation_trace") or trial["swap_bytes"] != [0, 0, 0]
                or len(samples) != panel["generate"] - 1 or not samples
                or len(trial["lanes"]) != 2 or len(control["lanes"]) != 2
                or trial["paired_steps"] != len(samples)
                or any(trial[k] != control[k] for k in ("paired_steps", "decode_tiles", "remote_picks"))
                or any(len(s) != 3 or any(type(n) is not int or n <= 0 for n in s) or s[2] >= s[1]
                       for s in samples)
                or sum(a + b for a, b, _ in samples) > trial["decode_seconds"] * 1e9):
            raise ValueError("Incomplete resident measurements")
        for a, b in zip(trial["lanes"], control["lanes"], strict=True):
            if (len(a["tokens"]) != panel["generate"] or any(a[k] != b[k] for k in (
                    "tokens", "logits_sha256", "prefill_logits_sha256", "tc_picks"))):
                raise ValueError("Resident replay changed numerical results")
        breakdown = trial.get("resident_callbacks_ns")
        if breakdown is not None:
            if len(breakdown) != len(samples):
                raise ValueError("Missing paired step attribution")
            for row, (_, elapsed, expert) in zip(breakdown, samples):
                if (row.keys() != COUNTS.keys() or any(type(v) is not int or v <= 0 for v in row.values())
                        or sum(row.values()) + expert >= elapsed):
                    raise ValueError("Invalid paired callback attribution")
        prepare, step, joint = zip(*samples, strict=True)
        results.append(dict(steps=len(samples), preparation_s=sum(prepare)/1e9,
                            resident_s=sum(step)/1e9, callbacks_s=sum(joint)/1e9, mean_step_ms=sum(step)/len(step)/1e6,
                            p95_step_ms=sorted(step)[(95*len(step)-1)//100]/1e6))
        if breakdown is not None:
            totals = {k: sum(row[k] for row in breakdown) for k in COUNTS}
            totals["other"] = sum(step) - sum(joint) - sum(totals.values())
            results[-1]["non_expert_ms"] = {k: v / len(step) / 1e6 for k, v in totals.items()}
    return results


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from inkling2_small_tc_pair import qualify

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("serial", "trace", "diagnostic"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    control = json.loads(args.trace.read_text())
    qualify(json.loads(args.serial.read_text()), control)
    print(json.dumps(summarize(json.loads(args.diagnostic.read_text()), control)))
