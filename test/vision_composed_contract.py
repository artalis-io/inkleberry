#!/usr/bin/env python3
"""Synthetic independent composition/rounding controls; no Torch or model."""
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import vision_patch_grader as fixtures
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import vision_composed as composed
from vision_patch_reference import CASES


def raw(values):
    return b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',x))[0]>>16) for x in values)


def update(receipt_path, directory, name, data):
    (directory/name).write_bytes(data)
    receipt=json.loads(receipt_path.read_text())
    receipt['files'][name]=hashlib.sha256(data).hexdigest()
    receipt_path.write_text(json.dumps(receipt))


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.Grader.setUpClass()
        cls.native=fixtures.Grader.native;cls.reference=fixtures.Grader.reference
        cls.operators=cls.reference.parent/'operators'
        shutil.copytree(cls.reference,cls.operators)
        cls.record=cls.reference/'reference.json';cls.op_record=cls.operators/'reference.json'
        norm=raw([1.0]*1024);sha=hashlib.sha256(norm).hexdigest()
        for path in [cls.native/'native.json',cls.record,cls.op_record]:
            value=json.loads(path.read_text());value['weight_sha256'][4:]=[sha,sha]
            path.write_text(json.dumps(value))
        value=json.loads(cls.record.read_text())
        value['composition']=dict(format_version=1,identity='inkling2-vision-patch-compositional-v1')
        cls.record.write_text(json.dumps(value))
        for name in ['norm-weight.bf16','norm-bias.bf16']:
            update(cls.record,cls.reference,name,norm)
        for w,h,c in CASES:
            n=((w+39)//40)*((h+39)//40)
            update(cls.record,cls.reference,f'{w}x{h}-c{c}.positions.bf16',raw([0.0]*(n*4*1024)))
        value=json.loads(cls.op_record.read_text());value['mode']='matched-operator-inputs'
        value['operand_sha256']={f'{w}x{h}-c{c}.{stage}.bf16':hashlib.sha256((cls.native/f'{w}x{h}-c{c}.{stage}.bf16').read_bytes()).hexdigest()
            for w,h,c in CASES for stage in ['projected','embeddings']}
        cls.op_record.write_text(json.dumps(value))
        cls.saved={p:p.read_bytes() for d in [cls.native,cls.reference,cls.operators] for p in d.iterdir()}

    @classmethod
    def tearDownClass(cls): fixtures.Grader.tearDownClass()

    def setUp(self):
        # Synthetic fixtures repeat identical constant rows. Evaluate each unique
        # row once; real capture qualification uses the uncached implementation.
        original = composed.norm_bounds
        @lru_cache(maxsize=16)
        def enclosure(row, weight, bias):
            return original(row, weight, bias)
        self.norm_patch = patch.object(composed, 'norm_bounds',
            lambda row,weight,bias: enclosure(tuple(row),tuple(weight),tuple(bias)))
        self.norm_patch.start()
        self.addCleanup(self.norm_patch.stop)

    def tearDown(self):
        for p,data in self.saved.items(): p.write_bytes(data)

    def test_rounding_and_closed_form(self):
        self.assertEqual(composed.round_bf16(1+2**-8),1.0)
        self.assertEqual(composed.round_bf16(1+3*2**-8),1.015625)
        self.assertEqual(composed.norm_bounds([1.0]*1024,[1.0]*1024,[1.0]*1024),[(1.0,1.0)]*1024)
        with self.assertRaises(ValueError):composed.norm_bounds([1.0],[],[])
        with self.assertRaises(ValueError):composed.f32(float('inf'))
        with self.assertRaises(ValueError):composed.gamma(2**24,2**-24)

    def test_complete_contract_still_requires_review(self):
        result=composed.qualify(self.native,self.reference,self.operators)
        self.assertTrue(result['contract_passed'])
        self.assertEqual(result['paired_operator_checks'],32)
        self.assertEqual(result['promotion'],'requires-review')
        self.assertFalse(result['vision_encoder_qualified'])

    def test_wrong_position_rejected_even_within_old_tolerance(self):
        name='1x1-c3.embeddings.bf16'
        values=[1.0]*5120;values[1024]=1.0078125
        (self.native/name).write_bytes(raw(values))
        receipt=json.loads(self.op_record.read_text())
        receipt['operand_sha256'][name]=hashlib.sha256((self.native/name).read_bytes()).hexdigest()
        self.op_record.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError,'position/class arithmetic mismatch'):
            composed.qualify(self.native,self.reference,self.operators)

    def test_wrong_norm_rejected_even_within_old_tolerance(self):
        name='1x1-c3.normalized.bf16';values=[1.0]*5120;values[1024]=1.0078125
        (self.native/name).write_bytes(raw(values))
        with self.assertRaisesRegex(ValueError,'normalization bound exceeded'):
            composed.qualify(self.native,self.reference,self.operators)

    def test_norm_identity_and_kernel_drift_fail_closed(self):
        path=self.reference/'norm-weight.bf16';path.write_bytes(raw([2.0]*1024))
        with self.assertRaisesRegex(ValueError,'tampered composition operand'):
            composed.qualify(self.native,self.reference,self.operators)
        # Updating the reference checksum still cannot change the native norm identity.
        update(self.record,self.reference,'norm-weight.bf16',raw([2.0]*1024))
        with self.assertRaisesRegex(ValueError,'norm weights do not match native weights'):
            composed.qualify(self.native,self.reference,self.operators)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'test/fixtures').mkdir(parents=True);(root/'cuda').mkdir()
            shutil.copyfile(ROOT/'test/fixtures/vision-composed-contract.json',root/'test/fixtures/vision-composed-contract.json')
            (root/'cuda/vision_patch.cu').write_text('changed')
            with patch.object(composed,'ROOT',root),self.assertRaisesRegex(ValueError,'kernel changed'):
                composed.qualify(self.native,self.reference,self.operators)

    def test_propagated_midpoint_does_not_erase_legacy_failure(self):
        tag='1x1-c3';pn=-0.016357421875;pr=-0.0164794921875;position=0.01031494140625
        for folder,value in [(self.native,pn),(self.reference,pr),(self.operators,pr)]:
            name=f'{tag}.projected.bf16';values=[1.0]*4096;values[0]=value
            if folder==self.native:(folder/name).write_bytes(raw(values))
            else:update(folder/'reference.json',folder,name,raw(values))
        positions=[0.0]*4096;positions[0]=position
        update(self.record,self.reference,f'{tag}.positions.bf16',raw(positions))
        native_embedding=[1.0]*5120;native_embedding[1024]=composed.round_bf16(pn+position)
        ref_embedding=[1.0]*5120;ref_embedding[1024]=composed.round_bf16(pr+position)
        for folder,values in [(self.native,native_embedding),(self.reference,ref_embedding),(self.operators,native_embedding)]:
            name=f'{tag}.embeddings.bf16'
            if folder==self.native:(folder/name).write_bytes(raw(values))
            else:update(folder/'reference.json',folder,name,raw(values))
        # Closed form for 1023 equal values and a single outlier, independent
        # of the implementation's reduction/interval computation.
        for folder,embedding in [(self.native,native_embedding),(self.reference,ref_embedding),(self.operators,native_embedding)]:
            a=embedding[1024];mu=(1023+a)/1024;variance=(1023/(1024**2))*(a-1)**2
            out=[1.0]*5120
            out[1024]=composed.round_bf16((a-mu)/math.sqrt(variance+1e-5)+1)
            value=composed.round_bf16((1-mu)/math.sqrt(variance+1e-5)+1)
            out[1025:2048]=[value]*1023
            name=f'{tag}.normalized.bf16'
            if folder==self.native:(folder/name).write_bytes(raw(out))
            else:update(folder/'reference.json',folder,name,raw(out))
        for folder in [self.reference,self.operators]:
            for kind,value in [('dot-f64',-0.016418514598626643),('abs-dot-f64',13.428804029186722)]:
                values=[1.0]*4096;values[0]=value
                update(folder/'reference.json',folder,f'{tag}.{kind}.f64',struct.pack('<4096d',*values))
        receipt=json.loads(self.op_record.read_text())
        for stage in ['projected','embeddings']:
            name=f'{tag}.{stage}.bf16';receipt['operand_sha256'][name]=hashlib.sha256((self.native/name).read_bytes()).hexdigest()
        self.op_record.write_text(json.dumps(receipt))
        result=composed.qualify(self.native,self.reference,self.operators)
        self.assertTrue(result['contract_passed'])
        self.assertFalse(result['legacy_comparison']['passed'])
        self.assertEqual(result['promotion'],'requires-review')


if __name__=='__main__':unittest.main()
