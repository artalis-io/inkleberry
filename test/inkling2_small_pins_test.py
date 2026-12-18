"""Fixed-route host pin analysis, no CUDA or checkpoint required."""
from collections import OrderedDict
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_pins import (coverage, owner_masks, owner_times, retained_masks, resident_bytes,
                                second_owner_pins, select, schedule, summarize)


class PinCoverage(unittest.TestCase):
    def test_mixed_schedule(self):
        trace = dict(decode_fills=[[[], []], [[[1, 4], [1, 2]], [[1, 3]]]])
        visits = list(schedule(trace, {(1, 2), (1, 3)}))
        self.assertEqual(visits, [(0, 1, 2, 1, 2, 1)])
        lines = [f"{r} {m} 0 1 2 1 {d} 10 {20 + d}" for r in range(4)
                 for m in (range(2) if r % 2 == 0 else (1, 0)) for d in range(2)]
        rows = list(summarize([visits[0][:4]], [None], iter(lines), mixed=True))
        self.assertEqual([r["mode"] for r in rows], [0, 1, 1, 0, 0, 1, 1, 0])
        self.assertEqual(rows[0]["ms"], 11e-6)

    def test_retain_only_completed_uploads(self):
        pools = [OrderedDict(), OrderedDict()]
        trace = dict(gpus=[dict(uploads=[(0, e) for e in (0, 0, 1, 0)]), dict(uploads=[(40, 0)])])
        rows = [(0, 3)]*4 + [(40, 2)]
        size = resident_bytes(0)
        self.assertEqual(retained_masks(trace, rows, pools, 2*size),
                         [(0, 1), (0, 3), (0, 1), (0, 1), (40, 0)])
        self.assertEqual(retained_masks(trace, rows, pools, 2*size)[0], (0, 3))
        self.assertEqual(list(pools[0]), [(0, 0)])
        self.assertFalse(pools[1])

    def test_owner_timing_requires_complete_reversals(self):
        lines = []
        for r in range(4):
            for arm in (range(3) if r % 2 == 0 else (2, 1, 0)):
                t = len(lines) * 10
                for d in (1, 0):
                    lines.append(f"{r} {arm} {d} {t+d} {t+10+arm+d}")
        self.assertEqual(owner_times(lines), [[(11+i)/1e9]*4 for i in range(3)])
        for bad in (lines[1:], lines + lines[:1], ["0 0 1 5 35"] + lines[1:]):
            with self.assertRaises(ValueError):
                owner_times(bad)

    def test_owner_masks_and_miss_order(self):
        # The hot prompt key on GPU 0 is already resident. The most
        # expensive future reload is an MX expert on the second stage.
        demand = [{"2": 1, "8": 15} for _ in range(48)]
        demand[0] = {"0": 9, "1": 7}
        trace = dict(demand=demand, gpus=[])
        tiers = []
        for g in range(2):
            start = [(l, e) for l in range(24*g, 24*g+24) for e in range(9)
                     if (l, e) in ((0, 0), (40, 0)) or e >= 2]
            visits = [(l, list(range(8)), [1] if l in (0, 40) else [0, 1])
                      for l in range(24*g, 24*g+24)]
            uploads = [(l, e) for l, _, missing in visits for e in missing]
            trace["gpus"].append(dict(start=start, visits=visits, uploads=uploads,
                                      payload=sum(resident_bytes(l) for l, _ in start)))
            size = sum(resident_bytes(l) for l, _ in uploads)
            trace["gpus"][-1]["final"] = trace["gpus"][-1]["payload"]
            tiers.append(dict(gpu=g, misses=len(uploads), hits=192-len(uploads),
                              staged_upload_bytes=size, expert_upload_bytes=size,
                              mxfp8_upload_bytes=sum(resident_bytes(l) for l, _ in uploads if l >= 40)))
        budget = resident_bytes(40)
        rows, chosen, stats = owner_masks(trace, tiers, 1, budget, 2)
        self.assertEqual(stats[0]["uploaded"], tiers[0]["expert_upload_bytes"])
        self.assertEqual(chosen, {(0, 1)})
        self.assertEqual([r for r in rows if r[1]], [(0, 1), (40, 2)])
        trace["gpus"][0]["uploads"].reverse()
        with self.assertRaisesRegex(ValueError, "Upload records"):
            owner_masks(trace, tiers, 1, budget, 2)
        trace["gpus"][0]["uploads"].reverse()
        tiers[1]["staged_upload_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "Upload records"):
            owner_masks(trace, tiers, 1, budget, 2)
        trace["gpus"][0]["visits"][0][2].clear()
        with self.assertRaisesRegex(ValueError, "Impossible hit"):
            owner_masks(trace, tiers, 1, budget, 2)

    def test_second_owner_warmup_ignores_first_owner_and_counts_only_misses(self):
        visits = [(24, [0, 0, 1], [0, 1]), (24, [0, 1], [1])]
        warmup = dict(gpus=[dict(visits=[(0, [0], [0])]*8), dict(visits=visits)])
        frozen = second_owner_pins(warmup, resident_bytes(24))
        self.assertEqual(frozen, {(24, 1)})
        visits.clear()
        self.assertEqual(frozen, {(24, 1)})
        self.assertFalse(second_owner_pins(warmup, 0))

    def test_shared_misses_charge_one_bank_in_first_pick_order(self):
        demand = [{"0": 9, "1": 7} for _ in range(48)]
        stages, tiers = [], []
        for g in range(2):
            layers = range(24*g, 24*g+24)
            start = [(l, e) for l in layers for e in range(2, 10)]
            visits = [(l, list(range(8)) + list(reversed(range(8))), [0, 1]) for l in layers]
            payload = sum(resident_bytes(l) for l, _ in start)
            stages.append(dict(start=start, visits=visits, payload=payload, final=payload))
            size = 2 * sum(resident_bytes(l) for l in layers)
            tiers.append(dict(gpu=g, misses=48, hits=336, expert_upload_bytes=size,
                              staged_upload_bytes=size, mxfp8_upload_bytes=16*resident_bytes(40)*g))
        trace = dict(demand=demand, gpus=stages)
        rows, _, stats = owner_masks(trace, tiers, 2, 0, 2, paired=True)
        self.assertEqual(rows, [(l, 0) for l in range(48) for _ in range(2)])
        self.assertEqual([s["misses"] for s in stats], [48, 48])
        pins = frozenset({(24, 1)})
        budget = resident_bytes(24)
        rows, chosen, _ = owner_masks(trace, tiers, 2, budget, 2, paired=True, frozen=pins)
        self.assertEqual(chosen, {(24, 0)})
        self.assertEqual(rows[48:50], [(24, 1), (24, 2)])
        self.assertTrue(all(mask == 0 for layer, mask in rows if layer != 24))
        for bad in ({(0, 0)}, {(24, 0), (24, 1)}):
            with self.assertRaisesRegex(ValueError, "warm-up set"):
                owner_masks(trace, tiers, 2, budget, 2, paired=True, frozen=bad)
        stages[1]["visits"][0][2].reverse()
        with self.assertRaisesRegex(ValueError, "pair miss order"):
            owner_masks(trace, tiers, 2, 0, 2, paired=True)

    def test_exact_budget(self):
        scores = {(0, 0): 3, (0, 2): 5, (40, 0): 4, (47, 1): 7}
        options = [subset for i in range(5) for subset in combinations(scores, i)]

        def size(keys):
            return sum(resident_bytes(k[0]) for k in keys)

        def value(keys):
            return sum(resident_bytes(k[0]) * scores[k] for k in keys)

        for budget in map(size, options):
            chosen = select(scores, budget)
            self.assertLessEqual(size(chosen), budget)
            self.assertEqual(value(chosen), max(value(s) for s in options if size(s) <= budget))
        with self.assertRaises(ValueError):
            select(scores, -1)

    def test_exclude_resident_and_isolate_future(self):
        nv = resident_bytes(0)
        trace = dict(initial=[[[0, 0]], []], demand=[{"0": 9, "1": 4, "2": 1}],
                     decode_fills=[[[[0, 2]], [[0, 1]]], [[[0, 2]], []]])
        result, chosen = coverage(trace, nv, {(0, 2)})
        self.assertEqual(chosen, {(0, 1)})
        self.assertEqual(result["new_bytes"], nv)
        self.assertEqual(result["previous_covered"], 2 * nv)
        self.assertEqual(result["prompt"]["covered"], 0)
        self.assertEqual(result["nonresident"]["covered"], nv)
        self.assertEqual(result["oracle"]["covered"], 2 * nv)
        self.assertEqual(result["nonresident"]["both"], 0)
        self.assertEqual(coverage(trace, 2 * nv, chosen)[0]["nonresident"]["both"], 1)
        trace["decode_fills"] = []
        self.assertEqual(coverage(trace, nv, chosen)[1], chosen)
