#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from batch2_projection_reference import analyze
from batch2_rounding import rounded
from fractions import Fraction


class Reference(unittest.TestCase):
    def fixture(self, root):
        # q=1, E4M3 scale=1, alpha=2: each dot is sum(x)*2.
        prefix = root/'projection-qrgs'
        Path(str(prefix)+'.json').write_text(json.dumps(dict(rows=2, cols=256, batch=2, visit=0,
                                                            kind=2, alpha_bits=0x40000000)))
        Path(str(prefix)+'.source.bin').write_bytes(b'\x22'*256)
        Path(str(prefix)+'.scales.bin').write_bytes(b'\x38'*32)
        Path(str(prefix)+'.x.f16').write_bytes(struct.pack('<512e', *([1]*256+[2]*256)))
        for variant in ['b1', 'b2']:
            (root/('projection-qrgs-'+variant+'.f32')).write_bytes(struct.pack('<4f',512,512,1024,1024))

    def test_rounding_ties_and_subnormals(self):
        self.assertEqual(rounded(Fraction(1)+Fraction(1,2048), 11, -24), 1)
        self.assertEqual(rounded(Fraction(1)+Fraction(3,2048), 11, -24), 1+2/1024)
        self.assertEqual(rounded(Fraction(1,2**25), 11, -24), 0)
        self.assertEqual(rounded(Fraction(3,2**25), 11, -24), 2**-23)
        self.assertEqual(rounded(Fraction(1)+Fraction(1,2**24), 24, -149), 1)

    def test_exact_and_perturbed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            result = analyze(root, 'qrgs')
            self.assertEqual(result['lanes'][0]['b1']['max_abs'], 0)
            (root/'projection-qrgs-b1.f32').write_bytes(struct.pack('<4f',513,512,1024,1024))
            result = analyze(root, 'qrgs')
            self.assertEqual(result['lanes'][0]['b2_closer_rows'], 1)
            self.assertEqual(result['lanes'][0]['equal_error_rows'], 1)
            self.assertEqual(result['lanes'][0]['b1']['max_abs'], 1)

    def test_singleton_rounding_can_be_less_accurate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            x = [0.0]*256; x[0] = 1; x[4] = 2**-12
            (root/'projection-qrgs.x.f16').write_bytes(struct.pack('<512e', *(x+x)))
            (root/'projection-qrgs-b1.f32').write_bytes(struct.pack('<4f', *([2.0]*4)))
            (root/'projection-qrgs-b2.f32').write_bytes(struct.pack('<4f', *([2+2**-11]*4)))
            result = analyze(root, 'qrgs')
            for lane in result['lanes']:
                self.assertGreater(lane['b1']['rmse'], 0)
                self.assertEqual(lane['b2']['rmse'], 0)
                self.assertTrue(all(s['bits_match'] for s in lane['singleton_software_samples']))

    def test_rejects_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix, data in [('.scales.bin', b'\x7f'*32), ('.x.f16', b''),
                                 ('-b2.f32', struct.pack('<4f',float('nan'),0,0,0))]:
                self.fixture(root)
                (root/('projection-qrgs'+suffix)).write_bytes(data)
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    analyze(root, 'qrgs')
            with self.assertRaises(ValueError):
                analyze(root, '../elsewhere')


if __name__ == '__main__':
    unittest.main()
