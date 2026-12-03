#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_batch2 import analyze_mma_profile


def fixture():
    rows = []
    baseline = [[101,102,103,200006], [201,202,203,204,205,206,200006]]
    schedule = [(0,True,0,-1,0), (1,True,0,-1,0)]
    schedule += [(-1,False,i%2,-1,i) for i in range(11)]
    schedule += [(-1,False,0,0,11), (-1,False,1,1,11), (0,False,1,-1,12), (1,False,1,-1,12)]
    for panel in range(3):
        rows.append(dict(kind='workload',pair=panel,cases=[[0,2],[3,5],[4,6]][panel]))
        for solo,capture,reverse,cancel,rep in schedule:
            tokens = [b[:1 if solo >= 0 and solo != i else 4 if cancel == i else len(b)]
                      for i,b in enumerate(baseline)]
            rows.append(dict(kind='pair',variant=1,group_level=3,grouped_head=1,reverse=reverse,
                             cancel_lane=cancel,repetition=rep,counts=list(map(len,tokens)),**{'pass':True}))
            rows.append(dict(kind='profile_trial',profile='grouped-mma-v1-experimental',physical_width=2,
                             group_level=3,solo_lane=solo,capture=capture,reverse=reverse,
                             cancel_lane=cancel,repetition=rep,tokens=tokens,**{'pass':True}))
    return rows


class MMAProfile(unittest.TestCase):
    def test_isolation_is_not_promotion(self):
        r = analyze_mma_profile(fixture(), {'exit_code':0})
        self.assertTrue(r['passed']); self.assertFalse(r['promotion_ready'])
        self.assertEqual(r['pair_trials'],51)

    def test_rejects_profile_or_dispatch_substitution(self):
        for field,value in [('profile','legacy-singleton-v1'),('physical_width',1),('group_level',0),
                            ('capture',False),('solo_lane',-1)]:
            rows=fixture(); rows[2][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze_mma_profile(rows,{'exit_code':0})
        rows=fixture(); rows[1]['group_level']=0
        with self.assertRaises(ValueError): analyze_mma_profile(rows,{'exit_code':0})

    def test_rejects_occupancy_corruption_and_incomplete_evidence(self):
        rows=fixture()
        # Same request changes a token only when a peer is present.
        rows[6]['tokens'][0][1]=999
        with self.assertRaises(ValueError): analyze_mma_profile(rows,{'exit_code':0})
        rows=fixture(); rows[2]['tokens'][1].append(99); rows[1]['counts'][1]+=1
        with self.assertRaises(ValueError): analyze_mma_profile(rows,{'exit_code':0})
        with self.assertRaises(ValueError): analyze_mma_profile(fixture()[:-1],{'exit_code':0})
        with self.assertRaises(ValueError): analyze_mma_profile(fixture(),{'exit_code':1})


if __name__ == '__main__':
    unittest.main()
