"""The prompt-only experiment may change cohort membership, never request identity."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_affinity import order, partition, permute
from benchmark_small_campaign import affinity_holdout
from summarize_small_affinity import measure


class Affinity(unittest.TestCase):
    def test_holdout_uses_body_and_is_reproducible(self):
        class Tokenizer:
            seen = 0

            def encode(self, text, *, add_special_tokens):
                self.seen += 1
                self.ids = [self.seen*1000 + i for i in range(512)]
                if add_special_tokens:
                    raise AssertionError("Raw continuations only")
                return self
        rows = affinity_holdout(Tokenizer())
        self.assertEqual(rows, affinity_holdout(Tokenizer()))
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(len(row) == 128 and row[0] % 1000 == 256 for row in rows))

    def test_fifo_ties_and_no_lookahead_beyond_two_cohorts(self):
        self.assertEqual(partition([[i]*128 for i in range(8)]), list(range(8)))
        prompts = [[i] + [i % 2]*127 for i in range(28)]
        indices = order(prompts)
        self.assertEqual(indices[:4], [0, 1, 2, 3])
        for start in range(4, 28, 8):
            self.assertEqual(indices[start:start+8],
                             [start+i for i in (0, 2, 4, 6, 1, 3, 5, 7)])
        with self.assertRaises(ValueError):
            order(prompts[:-1] + [prompts[0]])
        with self.assertRaises(ValueError):
            order(prompts[:-1])

    def test_identity(self):
        control = dict(prompts=[[0], [1]], runs=[dict(tokens=[10]), dict(tokens=[20])])
        trial = permute(control, [1, 0])
        self.assertEqual(trial["prompts"][0], [1])
        self.assertEqual(trial["runs"][0]["tokens"], [20])
        self.assertEqual(control["prompts"][0], [0])
        with self.assertRaises(ValueError):
            permute(control, [1, 1])

    def test_second_cohort_waits_for_first(self):
        def run(seconds):
            phase = dict(tokens=4, seconds=seconds, ttft=[1, 2, 3, 4],
                         experts=dict(upload_bytes=10, process_storage_read_bytes=30))
            return dict(prefill=phase, decode=phase, wall=phase, intervals=[[.5]*2]*4)
        indices = order([[i] + [i % 2]*127 for i in range(28)])
        result = measure([run(t) for t in (99, 10, 11, 12, 13, 14, 15)], indices)
        self.assertEqual(result["decode"]["pair_s"], [21, 25, 29])
        self.assertEqual(result["timelines"][5]["queued_ttft"], 11)
        self.assertEqual(result["timelines"][6]["queued_ttft"], 2)
        self.assertEqual(result["timelines"][13]["completion"], 14)
        self.assertEqual(result["timelines"][20]["wait"], 0)
        self.assertEqual(result["storage"], 180)
        self.assertEqual(result["emission_tps"], 2)
        self.assertEqual(result["itl_ms"], [500]*4)
