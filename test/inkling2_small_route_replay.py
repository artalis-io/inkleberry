#!/usr/bin/env python3
"""Check routing order and weighted reuse against small independent oracles."""

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_routes import Reuse, expert_bytes, replay, schedule


class ReplayTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
