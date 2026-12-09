#!/usr/bin/env python3
"""Synthetic grader controls; no model, Torch, CUDA or golden refresh."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from compare_vision_patch import compare
from vision_patch_reference import CASES, pinned_inventory


class Grader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='ifn-vision-grader-')
        cls.native = Path(cls.tmp.name)/'native'; cls.reference=Path(cls.tmp.name)/'reference'
        cls.native.mkdir(); cls.reference.mkdir()
        receipt=dict(format_version=1,cases=8,snapshots=32,repeat_exact=True,cancel_recovery=True,cleanup=True,weight_sha256=['a'*64]*6)
        cls.nreceipt=receipt
        (cls.native/'native.json').write_text(json.dumps(receipt))
        ref=dict(format_version=1,cases=8,dtype='BF16',device='CPU',weight_sha256=receipt['weight_sha256'],files={})
        for w,h,c in CASES:
            tag=f'{w}x{h}-c{c}'; n=((w+39)//40)*((h+39)//40)
            for stage,count in [('packed',n*4800),('projected',n*4*1024),('embeddings',(n*4+1)*1024),('normalized',(n*4+1)*1024)]:
                name=f'{tag}.{stage}.bf16'; raw=struct.pack('<H',0x3f80)*count
                (cls.native/name).write_bytes(raw);(cls.reference/name).write_bytes(raw)
                ref['files'][name]=hashlib.sha256(raw).hexdigest()
            for stage in ['dot-f64','abs-dot-f64']:
                name=f'{tag}.{stage}.f64';raw=struct.pack('<d',1.0)*(n*4*1024)
                (cls.reference/name).write_bytes(raw);ref['files'][name]=hashlib.sha256(raw).hexdigest()
        (cls.reference/'reference.json').write_text(json.dumps(ref))

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_inventory_pin_is_authoritative(self):
        path=Path(self.tmp.name)/'bad-inventory.json'
        path.write_text('[]')
        with self.assertRaisesRegex(ValueError,'inventory pin mismatch'):
            pinned_inventory(path)

    def test_complete(self):
        self.assertEqual(compare(self.native,self.reference)['snapshots'],32)

    def test_reject_mutations(self):
        cases=[('native','1x1-c3.packed.bf16',b'\0\0'),
               ('native','1x1-c3.packed.bf16',struct.pack('<H',0x7fc0)+struct.pack('<H',0x3f80)*4799),
               ('native','1x1-c3.embeddings.bf16',struct.pack('<H',0x3f81)+struct.pack('<H',0x3f80)*5119),
               ('reference','1x1-c3.dot-f64.f64',b'changed')]
        for folder,name,raw in cases:
            path=(self.native if folder=='native' else self.reference)/name
            old=path.read_bytes()
            with self.subTest(name=name):
                try:
                    path.write_bytes(raw)
                    with self.assertRaises((ValueError,KeyError)): compare(self.native,self.reference)
                finally: path.write_bytes(old)

    def test_incomplete_receipts(self):
        path=self.native/'native.json';old=path.read_bytes()
        for patch in [dict(cleanup=False),dict(cancel_recovery=False),dict(weight_sha256=['b'*64]*6)]:
            try:
                path.write_text(json.dumps(dict(self.nreceipt,**patch)))
                with self.assertRaises(ValueError): compare(self.native,self.reference)
            finally: path.write_bytes(old)

    def test_operator_replay_cannot_promote_end_to_end(self):
        path=self.reference/'reference.json';old=path.read_bytes()
        receipt=json.loads(old)
        receipt['mode']='matched-operator-inputs'
        receipt['operand_sha256']={f'{w}x{h}-c{c}.{stage}.bf16':hashlib.sha256((self.native/f'{w}x{h}-c{c}.{stage}.bf16').read_bytes()).hexdigest()
            for w,h,c in CASES for stage in ['projected','embeddings']}
        try:
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'cannot substitute'):
                compare(self.native,self.reference)
            result=compare(self.native,self.reference,matched=True)
            self.assertTrue(result['passed'])
            self.assertFalse(result['end_to_end_qualified'])
            receipt['operand_sha256']['1x1-c3.projected.bf16']='b'*64
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                compare(self.native,self.reference,matched=True)
        finally: path.write_bytes(old)

    def test_extra_capture(self):
        path=self.native/'extra.bf16';path.write_bytes(b'\0\0')
        try:
            with self.assertRaises(ValueError): compare(self.native,self.reference)
        finally: path.unlink()


if __name__=='__main__': unittest.main()
