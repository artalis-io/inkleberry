#!/usr/bin/env python3
"""Synthetic format-policy and fail-closed boundaries; no model or GPU required."""
import math
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
import struct
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import quantization_diagnosis as diagnosis
from quantization_diagnosis import audit, f32, fp4_code, nearest_scale, SCALE_VALUES


class Quantization(unittest.TestCase):
    def fixture(self):
        # Exactly represented block including positive and negative source weights.
        values=[6,-6,4,-4,3,-3,2,-2,1.5,-1.5,1,-1,.5,-.5,0,0]
        bf16=struct.pack('<16H',*(struct.unpack('<I',struct.pack('<f',v))[0]>>16 for v in values))
        alpha=f32(6/2688)
        codes=[fp4_code(f32(v*f32(1/f32(448*alpha)))) for v in values]
        packed=bytes(codes[i]|codes[i+1]<<4 for i in range(0,16,2))
        return [bf16,packed,bytes([126]),struct.pack('<16e',*([1]*16)),alpha]

    def test_rounding_ties_and_sign(self):
        for midpoint,code in zip((.25,.75,1.25,1.75,2.5,3.5,5),range(1,8)):
            self.assertEqual(fp4_code(midpoint),code)
            self.assertEqual(fp4_code(-midpoint),code|8)
            self.assertEqual(fp4_code(math.nextafter(midpoint,0)),code-1)
        self.assertEqual(fp4_code(-0.0),0)

    def test_all_scales_and_even_ties(self):
        for code,value in enumerate(SCALE_VALUES): self.assertEqual(nearest_scale(value),code)
        for code in range(126):
            mid=(SCALE_VALUES[code]+SCALE_VALUES[code+1])/2
            self.assertEqual(nearest_scale(mid),code if code%2==0 else code+1)
        self.assertEqual(nearest_scale(1e6),126)
        self.assertEqual(nearest_scale(0),0)

    def test_valid_and_corrupted_packing(self):
        args=self.fixture();result=audit(*args,shape=(1,16))
        self.assertEqual(result['scale_policy_mismatches'],0)
        self.assertEqual(result['fp4_policy_mismatches'],0)
        args[1]=bytes([args[1][0]^1])+args[1][1:]
        self.assertEqual(audit(*args,shape=(1,16))['fp4_policy_mismatches'],1)

    def test_scale_drift_is_visible(self):
        args=self.fixture();args[2]=bytes([125])
        self.assertEqual(audit(*args,shape=(1,16))['scale_policy_mismatches'],1)

    def test_controller_identity_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'state-0';b=root/'state-2';a.mkdir();b.mkdir()
            bf16,packed,scales,x,alpha=self.fixture()
            meta=dict(rows=1,cols=16,batch=1,position=0,visit=0,kind=2,
                      alpha_bits=struct.unpack('<I',struct.pack('<f',alpha))[0])
            (a/'projection-1.json').write_text(json.dumps(meta))
            meta.update(kind=0,alpha_bits=0x3f800000)
            (b/'projection-1.json').write_text(json.dumps(meta))
            for path,data in [(a/'projection-1.source.bin',packed),(a/'projection-1.scales.bin',scales),
                              (a/'projection-1.x.f16',x),(b/'projection-1.x.f16',x),
                              (b/'projection-1.source.bin',bf16)]:path.write_bytes(data)
            output=root/'report.json'
            with patch.object(diagnosis,'SHAPE',(1,16)),patch.object(sys,'argv',
                    ['audit','--matrix',str(root),'--output',str(output)]),patch('builtins.print'):
                diagnosis.main()
                self.assertEqual(json.loads(output.read_text())['result']['fp4_policy_mismatches'],0)
                with self.assertRaises(FileExistsError):diagnosis.main()
                output.unlink()
                meta['visit']=1;(b/'projection-1.json').write_text(json.dumps(meta))
                with self.assertRaises(ValueError):diagnosis.main()
                self.assertFalse(output.exists())
                meta['visit']=0;(b/'projection-1.json').write_text(json.dumps(meta))
                (b/'projection-1.x.f16').write_bytes(struct.pack('<16e',*([2]*16)))
                with self.assertRaises(ValueError):diagnosis.main()
                self.assertFalse(output.exists())

    def test_invalid_operands(self):
        for index in range(4):
            args=self.fixture();args[index]=args[index][:-1]
            with self.assertRaises(ValueError):audit(*args,shape=(1,16))
        args=self.fixture();args[4]*=2
        with self.assertRaises(ValueError):audit(*args,shape=(1,16))
        args=self.fixture();args[0]=b'\x80\x7f'+args[0][2:]
        with self.assertRaises(ValueError):audit(*args,shape=(1,16))
        args=self.fixture();args[2]=bytes([127])
        with self.assertRaises(ValueError):audit(*args,shape=(1,16))
        for invalid in (math.inf,math.nan,-1):
            with self.assertRaises(ValueError):nearest_scale(invalid)
        with self.assertRaises(ValueError):fp4_code(math.nan)
        with self.assertRaises(ValueError):audit(*self.fixture(),shape=(1,15))


if __name__=='__main__':unittest.main()
