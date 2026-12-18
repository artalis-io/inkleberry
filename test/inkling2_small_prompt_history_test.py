"""Prompt lookback must not select neighbors using the current or future layer."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_small_prompt_history import coverage, prompt_rows, resident_bytes


class PromptHistory(unittest.TestCase):
    def test_validate_prompt_demand_and_order(self):
        lines = [json.dumps([i, list(range(8))]) for i in range(48)]
        demand = [dict.fromkeys(map(str, range(8)), 1)] * 48
        self.assertEqual(prompt_rows(lines, 1, demand), [(tuple(range(8)),)*48])
        for bad in (lines[:-1], lines[::-1], [json.dumps([0, list(range(1, 9))])] + lines[1:]):
            with self.assertRaises(ValueError):
                prompt_rows(bad, 1, demand)

    def test_ties_choose_latest_only_after_first_layer(self):
        first = [list(range(8))] * 48
        second = [list(range(8))] + [list(range(8, 16))] * 47
        trace = dict(initial=[[], []], routes=[(l, list(range(8))) for l in range(48)],
                     decode_fills=[[[(l, 0)], []] for l in range(48)])
        result = coverage([first, second], [4, 5], trace, [4, 6])
        self.assertEqual(result["same"], result["upload"])
        self.assertEqual(result["union"], result["upload"])
        self.assertEqual(result["votes2_waste"], 0)
        self.assertEqual(result["after1"], 0)
        self.assertEqual(result["after1_waste"], 8*sum(map(resident_bytes, range(1, 48))))
        self.assertEqual(result["match8_waste"], result["after1_waste"])
        trace["initial"][0].append((1, 8))
        rerun = coverage([first, second], [4, 5], trace, [4, 6])
        self.assertEqual(result["union_waste"] - rerun["union_waste"], resident_bytes(1))
        self.assertEqual(result["after4"], sum(map(resident_bytes, range(4, 48))))

    def test_only_completed_decode_rows_extend_history(self):
        trace = dict(initial=[[], []], routes=[(l, list(range(8))) for l in range(48)]*2,
                     decode_fills=[[[(l, 0)], []] for l in range(48)]*2)
        result = coverage([], [], trace, [2, 2, 7])
        self.assertEqual(result["votes2"], 0)
        self.assertEqual(result["same"]*2, result["upload"])
        self.assertEqual(result["union"], result["same"])
        self.assertEqual(result["after1"], sum(map(resident_bytes, range(1, 48))))
