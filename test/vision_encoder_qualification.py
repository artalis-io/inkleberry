#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy,hashlib,json
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from compare_vision_encoder import metadata


class Qualification(unittest.TestCase):
    def test_qualified_kernel_prefix(self):
        p=json.loads((ROOT/'test/fixtures/vision-kernel-prefix.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/p['file']).read_bytes()[:p['bytes']]).hexdigest(),p['sha256'])
    def test_fp32_reference_pin_cannot_be_substituted(self):
        from compare_vision_encoder_fp32 import fp32_reference_pin
        data=b'original reference receipt'
        pin=dict(format_version=1,profile='inkling2-vision-fp32-v1',policy_sha256='a'*64,reference_receipt_sha256=hashlib.sha256(data).hexdigest())
        fp32_reference_pin(data,'a'*64,pin)
        with self.assertRaises(ValueError):fp32_reference_pin(data+b'changed','a'*64,pin)
        with self.assertRaises(ValueError):fp32_reference_pin(data,'b'*64,pin)
        bad=dict(pin,profile='inkling2-vision-bf16-v1')
        with self.assertRaises(ValueError):fp32_reference_pin(data,'a'*64,bad)

    def test_fp32_profile_is_explicit(self):
        from compare_vision_encoder_fp32 import fp32_metadata
        path=ROOT/'test/fixtures/vision-encoder-fp32-policy.json'
        policy=json.loads(path.read_text());pin=hashlib.sha256(path.read_bytes()).hexdigest()
        weights={f'role{i}':'a'*64 for i in range(422)}
        n=dict(format_version=1,mode='complete-encoder',profile=policy['profile'],tile=64,cleanup=True,weight_sha256=weights,cases=[])
        for i,(w,h,c) in enumerate(policy['cases']):
            tokens=((w+39)//40)*((h+39)//40)
            n['cases'].append(dict(index=i,tokens=tokens,positions=tokens*4+1,canonical_exact=True,repeat_exact=True,cancel_recovery=True,shape_recovery=True,elapsed_ns=[1]*5,captures=['a'*64]*28))
        r=dict(format_version=1,mode='complete-encoder',profile=policy['profile'],weight_sha256=weights,policy_sha256=pin,environment=dict(vision_dtype='float32'))
        fp32_metadata(n,r,policy,pin)
        for key,value in [('profile','inkling2-vision-bf16-v1'),('policy_sha256','x'*64),('environment',dict(vision_dtype='bfloat16'))]:
            bad=copy.deepcopy(r);bad[key]=value
            with self.assertRaises(ValueError,msg=key):fp32_metadata(n,bad,policy,pin)
        bad=copy.deepcopy(n);bad['profile']='inkling2-vision-bf16-v1'
        with self.assertRaises(ValueError):fp32_metadata(bad,r,policy,pin)
        source=(ROOT/'cuda/vision_fp32.cu').read_text()
        self.assertNotIn('CUDA_R_16BF',source)
        self.assertNotIn('__float2bfloat16',source)
        self.assertIn('CUBLAS_COMPUTE_32F_PEDANTIC',source)

    def test_fail_closed_receipts(self):
        policy=json.loads((ROOT/'test/fixtures/vision-encoder-policy.json').read_text())
        weights={f'role{i}':'a'*64 for i in range(422)}
        n=dict(format_version=1,mode='complete-encoder',profile=policy['profile'],tile=64,cleanup=True,weight_sha256=weights,cases=[])
        r=dict(format_version=1,mode='complete-encoder',profile=policy['profile'],weight_sha256=weights)
        for i,(w,h,c) in enumerate(policy['cases']):
            tokens=((w+39)//40)*((h+39)//40)
            n['cases'].append(dict(index=i,tokens=tokens,positions=tokens*4+1,canonical_exact=True,repeat_exact=True,cancel_recovery=True,shape_recovery=True,elapsed_ns=[1]*5,captures=['a'*64]*28))
        metadata(n,r,policy)
        for key,value in [('mode','memory-only'),('tile',7),('cleanup',False),('cases',n['cases'][:-1]),('weight_sha256',{})]:
            bad=copy.deepcopy(n);bad[key]=value
            with self.assertRaises(ValueError,msg=key):metadata(bad,r,policy)
        for key,value in [('index',True),('positions',0),('elapsed_ns',[True]*5),('captures',['a'*64]*27),('shape_recovery',False),('cancel_recovery',False)]:
            bad=copy.deepcopy(n);bad['cases'][0][key]=value
            with self.assertRaises(ValueError,msg=key):metadata(bad,r,policy)


if __name__=='__main__':unittest.main()
