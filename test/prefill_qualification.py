#!/usr/bin/env python3
"""Reject superficial cancellation claims and incomplete recovery histories."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_prefill import validate


def fixture():
    result=[]
    for profile in range(3):
        result.append(dict(kind='baseline',profile=profile,output=[42,200006]))
        for repetition in range(3):
            result.extend([dict(kind='prefill',profile=profile,repetition=repetition,passed=True,
                observed=2048,processed=4096,input_tokens=32768,generated=0,cancel_ns=300000000),
                dict(kind='recovery',profile=profile,repetition=repetition,passed=True,output=[42,200006])])
    return result+[dict(kind='end',passed=True)]


class PrefillProof(unittest.TestCase):
    def test_complete_matrix(self):self.assertEqual(len(validate(fixture())['cases']),9)
    def test_reject_incomplete_or_duplicate_history(self):
        for history in [fixture()[:-1],fixture()+[dict(kind='end',passed=True)],fixture()[1:]]:
            with self.assertRaises((ValueError,IndexError)):validate(history)
    def test_reject_preentry_full_prompt_decode_and_slow_cancel(self):
        for key,value in [('observed',0),('processed',32768),('generated',1),('cancel_ns',5000000000),('passed',False),('processed',1),('observed',True)]:
            history=fixture();history[1][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(history)
    def test_recovery_tokens_must_match_profile_baseline(self):
        history=fixture();history[2]['output']=[43,200006]
        with self.assertRaises(ValueError):validate(history)
    def test_reject_reordered_profile_or_repetition(self):
        for index,key,value in [(1,'profile',2),(2,'repetition',2),(7,'profile',0)]:
            history=copy.deepcopy(fixture());history[index][key]=value
            with self.assertRaises(ValueError):validate(history)


if __name__=='__main__':unittest.main()
