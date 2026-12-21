# SPDX-License-Identifier: Apache-2.0
"""Synthetic clock checks for the direct stream attribution report."""

import json
import unittest

from http_gaps import analyze


def fixture():
    trace = ["ifn_yield 1 0.1 0.25", "ifn_admit 1 7020 0 1"]
    log = []
    for i in range(16):
        t = 100 * (i + 1)
        trace.extend(f"ifn_yield {j} {t + j} {t + j + 0.25}" for j in range(1, 48))
        trace.append(f"ifn_admit 0 7415 {t} {t + 48}")
        log.extend(
            [
                json.dumps({"fragment_times": [t + 46.25, t + 47.25, t + 48.75]}),
                json.dumps(
                    {
                        "case": "json",
                        "slot": 0,
                        "incoming_tokens": 7415,
                        "begin_s": t - 1,
                        "elapsed_s": 51,
                        "gap_index": 1,
                        "peer_gap_ms": 1500,
                        "peer_first_ms": 47250,
                        "tokens": 20,
                    }
                ),
            ]
        )
    return log, trace


class Timing(unittest.TestCase):
    def test_tail_crossing(self):
        rows = analyze(*fixture())
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0]["layer"], 47)
        self.assertEqual(rows[0]["internal_max_ms"], 1000)
        self.assertEqual(rows[0]["internal_over_target"], 46)
        self.assertEqual(rows[0]["prompt_ms"], 750)
        self.assertEqual(rows[0]["outside_ms"], 750)
        self.assertEqual(rows[0]["borrowed_ms"], 0)
        self.assertEqual(rows[0]["survivor"], 1)

    def test_mid_prompt(self):
        log, trace = fixture()
        log[0] = json.dumps({"fragment_times": [101, 101.5, 103]})
        row = analyze(log, trace)[0]
        self.assertEqual(row["prompt_ms"], 1250)
        self.assertEqual(row["borrowed_ms"], 250)
        self.assertEqual(row["outside_ms"], 0)

    def test_reject_bad_evidence(self):
        for index, line in (
            (1, "ifn_yield 2 101 101.25"),
            (1, "ifn_yield 1 102 101.25"),
            (48, "ifn_admit 1 7415 100 148"),
            (48, "ifn_admit 0 7414 100 148"),
        ):
            log, trace = fixture()
            trace[index + 1] = line
            with self.subTest(line=line), self.assertRaises(RuntimeError):
                analyze(log, trace)
