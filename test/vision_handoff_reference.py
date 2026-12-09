#!/usr/bin/env python3
"""CPU correspondence and fail-closed grader regressions, not model evidence."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import compare_vision_handoff as compare
from vision_handoff_reference import chunks, selected


class Handoff(unittest.TestCase):
    def test_real_chunk_schedule_and_scalar_tail(self):
        self.assertEqual(list(chunks(2065)),[(0,2048),(2048,8),(2056,8),(2064,1)])
        for start in [2047,2061]:
            hits=[]
            for at,n in chunks(2065):
                hits.extend(i for i in range(at,at+n) if start<=i<start+4)
            self.assertEqual(hits,list(range(start,start+4)))

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.native=self.root/'native';self.ref=self.root/'ref'
        self.native.mkdir();self.ref.mkdir()
        self.raw=struct.pack('<'+'H'*(4*2304),*(0x3f80+(i%17) for i in range(4*2304)))
        self.feature=self.root/'features';self.feature.write_bytes(self.raw)
        self.pin=patch.object(compare,'FEATURE_SHA',hashlib.sha256(self.raw).hexdigest());self.pin.start()
        self.addCleanup(self.pin.stop);self.addCleanup(self.temp.cleanup)
        receipt=dict(native_checks_passed=True,golden_checks=3,mode=2,kv_format=1,spans=[2047,2061],prompt_tokens=2065,
                     teacher_forced=[40,12,309,17],graphs=False,mtp=False,seed=42)
        (self.native/'native.json').write_text(json.dumps(receipt))
        files={}
        for case,start in enumerate([2047,2061]):
            for pos in range(2069):
                if selected(pos):
                    for stage in ['embedding','final_norm']:
                        if stage=='embedding' and start<=pos<start+4:
                            row=pos-start
                            data=b''.join(b'\0\0'+self.raw[i:i+2] for i in range(row*4608,(row+1)*4608,2))
                        else:data=struct.pack('<2304f',*([1.0]*2304))
                        name=f'case-{case}-p{pos}-{stage}.f32'
                        for d in [self.native,self.ref]:(d/name).write_bytes(data)
                        files[name]=hashlib.sha256(data).hexdigest()
            for pos in range(2065,2069):
                name=f'case-{case}-p{pos}-logits.f32';data=bytes(200058*4)
                for d in [self.native,self.ref]:(d/name).write_bytes(data)
                files[name]=hashlib.sha256(data).hexdigest()
        pin=json.loads((compare.ROOT/'docs/design/vision-reference.json').read_text())
        self.report=dict(completed=True,feature_sha256=compare.FEATURE_SHA,
            reference_revision=pin['transformers_revision'],checkpoint_revision=pin['checkpoint_revision'],
            native_receipt_sha256=compare.digest(self.native/'native.json'),files=files,
            representation='Synthetic CPU fixture, not model qualification')
        (self.ref/'reference.json').write_text(json.dumps(self.report))

    def run_compare(self):return compare.compare(self.native,self.ref,self.feature)
    def test_structural_success_is_not_numerical_promotion(self):
        report=self.run_compare();self.assertTrue(report['structural_checks_passed'])
        self.assertEqual(report['files'],72)
        self.assertEqual(report['qualification'],'PENDING NUMERICAL REVIEW; not a V1 promotion')
        self.assertTrue(all(row['rmse']==0 for row in report['rows']))
        self.assertTrue(all(row['bit_identical'] for row in report['prefix_controls']))
    def test_reference_prefix_variation_is_exposed(self):
        name='case-1-p0-final_norm.f32'
        data=struct.pack('<2304f',*([2.0]*2304))
        (self.ref/name).write_bytes(data)
        self.report['files'][name]=hashlib.sha256(data).hexdigest()
        (self.ref/'reference.json').write_text(json.dumps(self.report))
        report=self.run_compare()
        control=next(x for x in report['prefix_controls'] if x['backend']=='reference' and x['position']==0)
        self.assertFalse(control['bit_identical']);self.assertEqual(control['rmse'],1.0)
        self.assertIn('PENDING',report['qualification'])
    def test_missing_last_position_fails(self):
        (self.native/'case-1-p2064-final_norm.f32').unlink()
        with self.assertRaises(ValueError):self.run_compare()
    def test_feature_re_normalization_fails(self):
        (self.native/'case-1-p2064-embedding.f32').write_bytes(bytes(2304*4))
        with self.assertRaisesRegex(ValueError,'placement/normalization'):self.run_compare()
    def test_nonfinite_logit_fails(self):
        p=self.native/'case-0-p2065-logits.f32';data=bytearray(p.read_bytes())
        data[:4]=struct.pack('<f',float('nan'));p.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'nonfinite'):self.run_compare()
    def test_reference_mutation_fails(self):
        (self.ref/'case-0-p0-final_norm.f32').write_bytes(bytes(2304*4))
        with self.assertRaisesRegex(ValueError,'capture changed'):self.run_compare()
    def test_wrong_reference_pin_fails(self):
        self.report['reference_revision']='wrong'
        (self.ref/'reference.json').write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):self.run_compare()
    def test_incomplete_native_receipt_fails(self):
        p=self.native/'native.json';v=json.loads(p.read_text());v['golden_checks']=2;p.write_text(json.dumps(v))
        with self.assertRaises(ValueError):self.run_compare()


if __name__=='__main__':unittest.main()
