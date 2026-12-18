"""Price transient expert slots without increasing either GPU's initial payload."""
import argparse
import json
from math import isqrt
from pathlib import Path

from replay_small_stages import WindowFrequency, replay, weight


class Transient(WindowFrequency):
    """Reuse the last low-score fill of matching size until it earns a hit."""

    def __init__(self, cutoff):
        super().__init__(match_slots=True)
        self.cutoff = cutoff
        self.slots = {}
        self.reused = 0

    def victim(self, held, newest=False, *, entries=None, reuse_bytes=0):
        candidate = self.slots.get(reuse_bytes)
        if candidate is not None and candidate not in held:
            self.reused += 1
            return candidate
        return super().victim(held, newest, entries=entries, reuse_bytes=reuse_bytes)

    def forget(self, key):
        size = weight(key)
        if self.slots.get(size) == key:
            del self.slots[size]
        super().forget(key)

    def touch(self, key, entries, prompt):
        size = weight(key)
        score = self.scores.get(key, 0)
        if self.slots.get(size) == key:
            del self.slots[size]
        elif score <= self.cutoff and key not in self.queues[score]:
            self.slots[size] = key
        super().touch(key, entries, prompt)


def screen(trace, cutoff):
    routes = trace["routes"]
    if (trace["width"] != 1 or not trace["striped"] or len(trace["initial"]) != 2
            or not routes or len(routes) % 48 or len(trace["demand"]) != 48):
        raise ValueError("Expected complete striped solo trace")
    for i, (layer, ids, *_) in enumerate(routes):
        if (layer != i % 48 or len(ids) != 8 or ids != sorted(set(ids))
                or not 0 <= ids[0] <= ids[-1] < 384):
            raise ValueError("Invalid solo picks")
    seeds = {(l, int(e)): 4 * min(7, isqrt(n) // 4)
             for l, row in enumerate(trace["demand"]) for e, n in row.items()}
    upload = fresh = reused = 0
    for gpu, start in enumerate(trace["initial"]):
        keys = set(map(tuple, start))
        if (not keys or len(keys) != len(start)
                or any(not 0 <= l < 48 or not 0 <= e < 384 or e % 2 != gpu for l, e in keys)):
            raise ValueError("Invalid starting stripe")
        size = sum(map(weight, keys))
        visits = [(l, [e for e in ids if e % 2 == gpu], None) for l, ids, *_ in routes]
        policy = Transient(cutoff) if cutoff is not None else None
        stats = replay(dict(start=start, payload=size, final=size, visits=visits), seeds, ranking=policy)
        upload += stats["upload"]
        fresh += stats["fresh"]
        if policy:
            reused += policy.reused
    return dict(steps=len(routes)//48, upload=upload, fresh=fresh, reused=reused)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    path = parser.parse_args().trace
    trace = json.loads(path.read_text())
    for cutoff in (None, 0, 4, 8, 16, 31):
        print(json.dumps(dict(path=str(path), cutoff=cutoff, **screen(trace, cutoff))))
