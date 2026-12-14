#!/usr/bin/env python3
"""Check routing order and weighted reuse against small independent oracles."""

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_routes import Reuse, expert_bytes, replay, schedule
from analyze_small_pinning import coverage, select_sources
from compare_small_admission import Adaptive, compare
from inkling2_small_blocks import replay_blocks, resident_bytes


class ReplayTest(unittest.TestCase):
    def test_bounded_pinned_sources(self):
        size = resident_bytes(0)
        a, b, c = (0, 0), (0, 1), (0, 2)
        train = {"train": [("prompt", [a]), ("prompt", [b])]}
        other = {"test": [("prompt", [a]), ("continuation", [b]), ("continuation", [c])]}
        measured = coverage(train, other, size, size)["holdout"]
        self.assertEqual(measured["prompt"],
                         dict(upload=size, profiled=size, recent=size, first_fit=size, placed=size))
        self.assertEqual(measured["continuation"],
                         dict(upload=2*size, profiled=0, recent=size, first_fit=0, placed=2*size))
        tiny = coverage(train, other, size, size-1)["holdout"]
        self.assertEqual(tiny["prompt"]["recent"], 0)
        self.assertEqual(tiny["prompt"]["profiled"], 0)
        self.assertEqual(select_sources({(40, 0): 3, a: 2, b: 1}, size), {a})

    def test_repeat_evictions_do_not_use_future_accesses(self):
        size = resident_bytes(0)
        a, b = (0, 0), (0, 1)
        train = {"a": [("prompt", [a]), ("prompt", [a]), ("prompt", [b])]}
        other = {"b": [("prompt", [a]), ("prompt", [b]), ("continuation", [a])]}
        result = coverage(train, other, size, size, eviction_threshold=2)
        self.assertEqual(result["training"]["prompt"]["placed"], 0)
        self.assertEqual(result["holdout"]["prompt"]["placed"], size)
        self.assertEqual(result["holdout"]["prompt"]["recent"], 0)
        self.assertEqual(result["holdout"]["continuation"]["recent"], size)
        with self.assertRaises(ValueError):
            coverage(train, other, size, size, eviction_threshold=0)

    def test_multiple_victims_and_oversize_payloads(self):
        size, big = resident_bytes(0), resident_bytes(40)
        a, b, c = (24, 0), (24, 1), (40, 0)
        cases = {"a": [("prompt", [a, b]), ("continuation", [c])]}
        r = coverage(cases, cases, 2*size, size)["training"]
        self.assertEqual(r["continuation"]["placed"], 2*size)
        self.assertEqual(r["continuation"]["first_fit"], 0)
        r = coverage(cases, cases, 0, big)["holdout"]
        self.assertEqual(r["prompt"]["first_fit"], size)
        self.assertEqual(r["continuation"]["placed"], 0)

    def test_sequential_preserves_request_order_and_pin_ownership(self):
        size = resident_bytes(0)
        a, b = (0, 0), (0, 1)
        cases = {"a": [("prompt", [a])] * 2, "b": [("prompt", [b])] * 2}
        serial = coverage({}, cases, size, size, order="sequential")["holdout"]["prompt"]
        mixed = coverage({}, cases, size, size)["holdout"]["prompt"]
        self.assertEqual((serial["upload"], serial["first_fit"]), (2*size, size))
        self.assertEqual((mixed["upload"], mixed["first_fit"]), (4*size, 2*size))
        self.assertEqual((mixed["placed"], mixed["recent"]), (3*size, 2*size))

    def test_pinned_sources_respect_device_split(self):
        size = resident_bytes(0)
        a, b = (0, 1), (24, 1)
        cases = {"a": [("prompt", [a, b])]}
        metrics = coverage(cases, cases, size, size)["holdout"]["prompt"]
        self.assertEqual(metrics["upload"], 0)
        with self.assertRaises(ValueError):
            coverage(cases, cases, size, -1)

    def test_temporal_blocks_preserve_phase_and_lane_boundaries(self):
        token = [(layer, slot) for layer in range(48) for slot in range(8)]
        rows = [("prompt", token)] * 3 + [("continuation", token)]
        cases = {"a": rows, "b": rows}
        cold, warm = replay_blocks(cases, 2, [1 << 40, 1 << 40])
        payload = sum(resident_bytes(layer) * 8 for layer in range(48))
        self.assertEqual(cold["prompt"]["blocks"], 4)
        self.assertEqual(cold["prompt"]["distinct_bytes"], 4 * payload)
        self.assertEqual(cold["prompt"]["selected_bytes"], 6 * payload)
        self.assertEqual(cold["continuation"]["distinct_bytes"], 2 * payload)
        self.assertEqual(cold["prompt"]["upload_bytes"], payload)
        self.assertEqual(warm["prompt"]["upload_bytes"], 0)
        self.assertEqual(warm["prompt"]["resident"], 48 * 6)

    def test_temporal_order_changes_cache_reuse_under_pressure(self):
        token = [(layer, slot) for layer in range(48) for slot in range(8)]
        cases = {"a": [("prompt", token)] * 2}
        budgets = [8 * resident_bytes(0), 0]
        serial = next(replay_blocks(cases, 1, budgets))["prompt"]
        pair = next(replay_blocks(cases, 2, budgets))["prompt"]
        self.assertEqual(serial["resident"], 0)
        self.assertEqual(pair["resident"], 24)
        self.assertEqual(serial["upload_bytes"] - pair["upload_bytes"], 24 * budgets[0])
        with self.assertRaises(ValueError):
            next(replay_blocks(cases, 0, budgets))

    def test_weighted_reuse_matches_distinct_set_oracle(self):
        random_source = random.Random(12)
        items = [(random_source.choice((1, 41)), random_source.randrange(13)) for _ in range(1000)]
        reuse = Reuse(len(items))
        last = {}
        expected = []
        for position, expert in enumerate(items):
            if expert in last:
                window = set(items[last[expert] + 1:position])
                expected.append(sum(expert_bytes(layer) for layer, _ in window))
            last[expert] = position
            reuse.access(expert, expert_bytes(expert[0]))
        self.assertEqual(expected, reuse.distances)
        self.assertEqual(len(last), reuse.report()["cold_accesses"])

    def test_interleave_preserves_lane_order_and_charges_each_phase(self):
        a, b = (0, 0), (0, 1)
        cases = {"a": [("prompt", [a]), ("continuation", [a]), ("continuation", [a])],
                 "b": [("prompt", [b]), ("continuation", [b])]}
        self.assertEqual([a, b, a, b, a],
                         [experts[0] for _, experts in schedule(cases, "interleaved")])
        for order in ("serial", "interleaved"):
            result = replay(cases, order, [0, 1], [1])
            self.assertEqual(result["positions_by_phase"], {"prompt": 2, "continuation": 3})
            cold, cached = result["simulations"]
            size = expert_bytes(0)
            self.assertEqual(cold["host_to_device_payload_bytes"], 5 * size)
            self.assertEqual(cached["host_to_device_payload_bytes"], 2 * size)
            self.assertEqual(cached["ssd_payload_bytes_per_token_by_phase"],
                             {"prompt": size, "continuation": 0})

    def test_interleaving_can_evict_the_serial_working_set(self):
        cases = {}
        for case, begin in (("a", 0), ("b", 40)):
            experts = [(0, expert) for expert in range(begin, begin + 40)]
            cases[case] = [("prompt", experts), ("continuation", experts)]
        serial = replay(cases, "serial", [1], [1])["simulations"][0]
        interleaved = replay(cases, "interleaved", [1], [1])["simulations"][0]
        self.assertEqual(serial["ram_hits_including_vram"], 80)
        self.assertEqual(interleaved["ram_hits_including_vram"], 0)
        self.assertEqual(interleaved["ssd_reread_payload_bytes"], 80 * expert_bytes(0))

    def test_adaptive_keeps_reused_experts_through_a_scan(self):
        size = expert_bytes(0)
        cache = Adaptive(4 * size, 25, 1000)
        hot = [(0, expert) for expert in range(3)]
        for _ in range(8):
            for key in hot:
                cache.access(key)
        for expert in range(3, 40):
            cache.access((0, expert))
            self.assertLessEqual(cache.window_bytes, size)
            self.assertLessEqual(cache.protected_bytes, 3 * size)
        before = cache.hits
        for key in hot:
            cache.access(key)
        self.assertEqual(cache.hits - before, len(hot))
        self.assertGreater(cache.rejections, 0)

    def test_admission_accounts_for_every_displaced_expert(self):
        small, large = expert_bytes(0), expert_bytes(40)
        cache = Adaptive(4 * small, 50, 100)
        one, two, candidate = (0, 0), (0, 1), (40, 0)
        cache.frequency = {one: 2, two: 2, candidate: 2}
        cache.admit(one, small)
        cache.admit(two, small)
        cache.admit(candidate, large)
        self.assertEqual(list(cache.protected), [one, two])
        cache.frequency[candidate] = 3
        cache.admit(candidate, large)
        self.assertEqual(list(cache.protected), [candidate])

    def test_adaptation_ages_old_frequency(self):
        size = expert_bytes(0)
        cache = Adaptive(4 * size, 25, 4)
        old, new = (0, 0), (0, 1)
        for _ in range(32):
            cache.access(old)
        for _ in range(32):
            cache.access(new)
        self.assertNotIn(old, cache.frequency)
        self.assertGreaterEqual(cache.frequency[new], 1)

    def test_warmup_updates_residency_without_counting_its_cost(self):
        expert = (0, 0)
        warmup = {"warm": [("prompt", [expert])]}
        heldout = {"heldout": [("continuation", [expert])]}
        result = compare(heldout, 1 << 30, 24, 10, 64, 1, warmup, 1)
        for rows in result.values():
            self.assertEqual(rows[0]["accesses"], {"continuation": 1})
            self.assertEqual(rows[0]["hits"], {"continuation": 1})
            self.assertEqual(rows[0]["continuation_mean_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
