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
