"""Small stage-local demand replay must reconcile real bytes before modeling."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_small_stages import account, analyze, replay, resident_bytes


class Stages(unittest.TestCase):
    def setUp(self):
        # One shared route per layer. Start with one expert that will be
        # lost before first use, then force a second visit to every layer.
        self.size = resident_bytes(0)
        self.stage = dict(start=[(23, i) for i in range(8)], payload=8*self.size, final=8*self.size,
                          visits=[(l, list(range(8))*2, list(range(8))) for l in range(24)]*2)
        self.tier = dict(gpu=0, hits=384, misses=384, expert_upload_bytes=384*self.size,
                         mxfp8_upload_bytes=0)

    def test_components_and_held_slots(self):
        observed = account(self.stage, 0, self.tier, 4)
        self.assertEqual(observed["lost_initial"], 8*self.size)
        self.assertEqual(observed["compulsory"], 184*self.size)
        self.assertEqual(observed["reload"], 192*self.size)
        self.assertEqual(observed["fixed_floor"], observed["uploaded"])
        self.assertEqual(replay(self.stage, {}), dict(upload=384*self.size, fresh=0))

    def test_invalid_captures(self):
        for key, value in (("gpu", 1), ("hits", 383), ("expert_upload_bytes", 0), ("mxfp8_upload_bytes", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                account(self.stage, 0, dict(self.tier, **{key: value}), 4)
        for visit in ((1, list(range(8))*2, []), (0, [0]*16, []),
                      (0, list(range(8))*2, []), (0, list(range(8))*2, [9])):
            with self.subTest(visit=visit), self.assertRaises(ValueError):
                account(dict(self.stage, visits=[visit]+self.stage["visits"][1:]), 0, self.tier, 4)

    def test_prompt_seed_and_counters(self):
        visits = [(l, list(range(8))*2, list(range(8))) for l in range(24, 48)]*2
        second = dict(self.stage, visits=visits, payload=8*resident_bytes(40), final=8*resident_bytes(40),
                      start=[(40, i) for i in range(8, 16)])
        mx = 8*8*2*resident_bytes(40)
        tier = dict(self.tier, gpu=1, mxfp8_upload_bytes=mx, expert_upload_bytes=256*self.size+mx)
        run = dict(lanes=[dict(tokens=[0, 1])]*4, cache_trial="stage-local-sqrt7-match32",
                   decode_expert_tiers=[self.tier, tier])
        trace = dict(demand=[{str(i): 4 for i in range(8)} for _ in range(48)],
                     gpus=[self.stage, second])
        prompts = [[1]]*4
        stats = analyze(trace, run, prompts, 2)
        self.assertEqual(stats["transitions"], 4)
        self.assertEqual(stats["stages"][1]["scale1"]["upload"], tier["expert_upload_bytes"])
        trace["demand"][5]["1"] += 1
        with self.assertRaises(ValueError):
            analyze(trace, run, prompts, 2)

    def test_variable_sizes_and_slot_matching(self):
        mx = resident_bytes(40)
        stage = dict(payload=mx+8*self.size, final=mx+8*self.size, start=[(40, 0)]+[(0, i) for i in range(8)],
                     visits=[(1, list(range(8))*2, list(range(8))),
                             (40, [0], [])])
        self.assertEqual(replay(stage, {}), dict(upload=8*self.size, fresh=0))
        with self.assertRaises(RuntimeError):
            replay(dict(stage, start=[(0, 0)]), {})


if __name__ == "__main__":
    unittest.main()
