#!/usr/bin/env python3
"""Independent format/reference oracle and corruption failure boundaries."""
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from projection_reference import analyse, bf16_row, nvfp4_row, scale, residual, decomposition, controls

class Projection(unittest.TestCase):
    def fixture(self,root,kind=2):
        def write(suffix,data):(root/('projection-1.'+suffix)).write_bytes(data)
        meta=dict(rows=2,cols=16,batch=2048,position=0,visit=0,kind=kind,alpha_bits=0x3f800000)
        write('json',json.dumps(meta).encode())
        write('x.f16',struct.pack('<16e',*([1]*15+[2])))
        first=[0,.5,1,1.5,2,3,4,6,-0.0,-.5,-1,-1.5,-2,-3,-4,-6]
        weights=first+[1]*16
        write('weights.f16',struct.pack('<32e',*weights))
        if kind==2:
            write('source.bin',bytes.fromhex('1032547698badcfe')+bytes([0x22])*8)
            write('scales.bin',bytes([0x38,0x38]))
        else:
            bits=struct.unpack('<32I',struct.pack('<32f',*weights))
            write('source.bin',struct.pack('<32H',*(v>>16 for v in bits)))
        write('y.f32',struct.pack('<2f',-6,17))

    def test_all_fp4_codes_and_scale_boundaries(self):
        expected=[0,.5,1,1.5,2,3,4,6,-0.0,-.5,-1,-1.5,-2,-3,-4,-6]
        self.assertEqual(nvfp4_row(bytes.fromhex('1032547698badcfe'),bytes([0x38])),struct.pack('<16e',*expected))
        self.assertEqual(scale(1),2**-9)
        self.assertEqual(scale(0x7e),448)
        for code in [-1,0x7f,0x80,True]:
            with self.assertRaises(ValueError):scale(code)

    def test_bf16_subnormal_rounding_and_negative_zero(self):
        # 2^-25 is halfway to the smallest FP16 subnormal; RNE chooses zero.
        values=bytes.fromhex('008000330133c033')
        self.assertEqual(bf16_row(values),struct.pack('<4H',0x8000,0,1,2))
        with self.assertRaises(ValueError):bf16_row(bytes.fromhex('807f'))

    def test_all_coordinates_and_both_representations(self):
        for kind in (0,2):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root,kind);r=analyse(root,shape=(2,16))
                self.assertEqual(r['reference'],[-6,17])
                self.assertEqual(r['prepared_elements_verified'],32)
                self.assertEqual(r['arithmetic']['max_abs'],0)
                self.assertEqual(r['arithmetic']['bound_violations'],0)

    def test_wrong_preparation_and_truncated_operands_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'projection-1.weights.f16';data=p.read_bytes()
            for broken in [data[:-1],struct.pack('<e',1)+data[2:]]:
                p.write_bytes(broken)
                with self.assertRaises(ValueError):analyse(root,shape=(2,16))

    def test_output_corruption_exceeds_predeclared_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            (root/'projection-1.y.f32').write_bytes(struct.pack('<2f',-5,17))
            r=analyse(root,shape=(2,16))
            self.assertEqual(r['arithmetic']['bound_violations'],1)
            self.assertEqual(r['arithmetic']['worst_row'],0)

    def test_invalid_identity_scale_and_nonfinite_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'projection-1.json';m=json.loads(p.read_text())
            for key,value in [('rows',True),('alpha_bits',0),('visit',1),('kind',1)]:
                bad=dict(m);bad[key]=value;p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):analyse(root,shape=(2,16))
            p.write_text(json.dumps(m));(root/'projection-1.scales.bin').write_bytes(bytes([127,56]))
            with self.assertRaises(ValueError):analyse(root,shape=(2,16))
            self.fixture(root);(root/'projection-1.y.f32').write_bytes(struct.pack('<2f',math.nan,17))
            with self.assertRaises(ValueError):analyse(root,shape=(2,16))

    def test_weight_attribution_requires_identical_inputs_and_kv_controls(self):
        import copy
        names=['x.f16','json','source.bin','weights.f16','y.f32','scales.bin']
        rows=[dict(hashes={'projection-1.'+n:'0'*64 for n in names}) for _ in range(4)]
        self.assertTrue(controls(rows)['fixed_weight_kv_controls_byte_identical'])
        for name in ['x.f16','weights.f16','y.f32']:
            bad=copy.deepcopy(rows);bad[1]['hashes']['projection-1.'+name]='1'*64
            with self.assertRaises(ValueError):controls(bad)

    def test_decomposition_keeps_arithmetic_separate(self):
        a=dict(observed=[3,5],reference=[2,4]);b=dict(observed=[1,1],reference=[1,1])
        result=decomposition(a,b)
        self.assertEqual(result['arithmetic_delta_rms'],1)
        self.assertAlmostEqual(result['observed_delta_rms'],math.sqrt(10))
        with self.assertRaises(ValueError):residual([1],[1],[math.inf])
        result=residual([1],[0],[0])
        self.assertEqual(result['bound_violations'],1)
        self.assertIsNone(result['max_bound_ratio'])

if __name__=='__main__':unittest.main()
