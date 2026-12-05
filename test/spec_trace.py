#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import json
import sys
import struct
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from analyze_spec_trace import compare,load


class Trace(unittest.TestCase):
    def fixture(self,root,temporal,values):
        blob=struct.pack('<3f',*values)
        (root/f'temporal-{temporal}.bin').write_bytes(blob)
        (root/f'temporal-{temporal}.jsonl').write_text(json.dumps(dict(position=30,visit=48,stage='logits',width=3,dtype='f32',offset=0))+'\n')

    def test_exact_and_near_tie_are_reported_without_waiver(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.fixture(root,1,[2,1.9999,0]);self.fixture(root,2,[2,1.9999,0])
            self.assertIsNone(compare(root)['first_difference'])
            self.fixture(root,2,[1.9998,1.9999,0]);r=compare(root)
            self.assertEqual(r['first_difference']['position'],30)
            self.assertFalse(r['first_logit_disagreement']['argmax_equal'])
            self.assertLess(r['first_logit_disagreement']['ar_margin'],.001)

    def test_isolated_replay_requires_identical_kv_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for temporal,values in ((1,[1,2,3]),(2,[1,2.1,3])):
                (root/f'temporal-{temporal}.bin').write_bytes(struct.pack('<3e',*values))
                (root/f'temporal-{temporal}.jsonl').write_text(json.dumps(dict(position=2,visit=0,stage='attention_gated_half',width=3,dtype='f16',offset=0))+'\n')
                for kind in ('k','v'):(root/f'kv-{temporal}-{kind}-0.bin').write_bytes(b'known-causal-cache')
            (root/'attention-replay.f32').write_bytes(struct.pack('<3f',1,2,3))
            result=compare(root)['attention_replay']
            self.assertTrue(result['singleton_replay_matches_ar_half'])
            self.assertFalse(result['singleton_replay_matches_temporal_half'])
            self.assertTrue(result['kv']['v']['identical'])
            (root/'kv-2-v-0.bin').write_bytes(b'changed-cache')
            self.assertFalse(compare(root)['attention_replay']['kv']['v']['identical'])
            (root/'kv-2-v-0.bin').unlink()
            with self.assertRaises(ValueError):compare(root)

    def test_nonfinite_truncation_offset_and_duplicate_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for values in ([float('nan'),1,2],[float('inf'),1,2]):
                self.fixture(root,1,values)
                with self.assertRaises(ValueError):load(root,1)
            self.fixture(root,1,[1,2,3]);p=root/'temporal-1.bin';p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):load(root,1)
            self.fixture(root,1,[1,2,3]);p=root/'temporal-1.jsonl';p.write_text(p.read_text()*2)
            with self.assertRaises(ValueError):load(root,1)


if __name__=='__main__':unittest.main()
