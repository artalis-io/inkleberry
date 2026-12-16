"""Integrity checks for the independent Small decoder replay."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_small_campaign import summarize
from replay_small_decode import HEADER, VECTOR, RECORD, LAYERS, STEPS, PROVENANCE, record, traffic, verify
from replay_small_placement import placement
from replay_small_continuation import replay
from inkling2_small_blocks import resident_bytes


class Decode(unittest.TestCase):
    def test_continuation(self):
        initial = [[[layer, e] for layer in range(48) for e in range(g, 8, 2)] for g in range(2)]
        routes = [[layer, list(range(8)), 0, 100, 0] for layer in range(48)]
        trace = dict(initial=initial, routes=routes)
        self.assertEqual(replay(trace, 1, [0, 0])["uploads"], [0, 0])
        size = resident_bytes(47)
        remote = replay(trace, 1, [0, 0], mode="peer-hits")
        self.assertEqual((remote["remote_layers"], remote["remote_rows"]), (48, 192))
        routes[-1][1][-2:] = [8, 9]
        routes[-1][2] = 2 * size
        result = replay(trace, 1, [0, 2 * size])
        self.assertEqual(result["uploads"], [size, size])
        local = replay(trace, 1, [0, 2 * size], mode="peer-hits")
        self.assertEqual(local["uploads"], [0, 2 * size])
        self.assertEqual(result["layer_max_sum"], size)
        self.assertEqual(result["compulsory"], 2 * size)
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 0])
        with self.assertRaises(ValueError):
            replay(trace, 2, [0, 2 * size])
        routes[-1][1][-1] = 8
        with self.assertRaises(ValueError):
            replay(trace, 1, [0, 2 * size])

    def test_record(self):
        def row(ids, weight=1.0):
            return HEADER.pack(0, *ids, *([weight]*8)) + bytes(VECTOR) + b"x"*VECTOR
        valid = row(range(8))
        ids, route, x, y = record(BytesIO(valid), 0, 0)
        self.assertEqual((ids, route, x, y), (list(range(8)), valid[4:68], bytes(VECTOR), b"x"*VECTOR))
        for bad in (valid[:-1], row(range(377, 385)), row([0]*8), row(range(8), float("nan"))):
            with self.assertRaises(ValueError):
                record(BytesIO(bad), 0, 0)
        with self.assertRaises(ValueError):
            record(BytesIO(valid*2), 0, 1)

    def test_union(self):
        plans = placement([])
        size = resident_bytes(0)
        steps = [[[list(range(8)), list(range(4, 12))]]]
        cap = [12*size]*2
        replay = traffic([], steps, plans["stripe"], cap)
        self.assertEqual(replay["distinct"], 12)
        self.assertEqual(replay["picks"], 16)
        self.assertEqual(replay["cold_uploads"], [12*size])
        self.assertEqual(replay["uploads"], [0])
        self.assertEqual(replay["peer"], 10*VECTOR)
        with self.assertRaises(ValueError):
            traffic([], steps, plans["layer"], [11*size]*2)

    def test_source_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture, baseline = Path(tmp)/"source", Path(tmp)/"reference"
            capture.mkdir()
            baseline.mkdir()
            report = dict(PROVENANCE, profile="cpu-avx2-fp32-v1", layer_cut=24, generate=128,
                          prompts=[[i]*128 for i in range(4)],
                          runs=[dict(tokens=[i]*128, logits_sha256="b"*64, decode_capture=True)
                                for i in range(4)])
            for i in range(4):
                with (capture/f"decode-{i}.bin").open("xb") as f:
                    f.truncate(RECORD*LAYERS*STEPS)
            for d in (capture, baseline):
                (d/"generation.json").write_text(json.dumps(report))
            self.assertEqual(verify(capture, baseline), report["prompts"])
            for field, invalid in (("revision", "other"), ("profile", "other")):
                (baseline/"generation.json").write_text(json.dumps({**report, field: invalid}))
                with self.assertRaises(ValueError):
                    verify(capture, baseline)
            report["runs"][3]["logits_sha256"] = "0"*64
            (baseline/"generation.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verify(capture, baseline)

    def test_capture_is_not_a_timing_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)/"generation.json"
            for flag in ("decode_capture", "continuation_trace"):
                report.write_text(json.dumps(dict(prompts=[[1]], runs=[{flag: True}])))
                with self.assertRaisesRegex(ValueError, "diagnostic"):
                    summarize(report)


if __name__ == "__main__":
    unittest.main()
