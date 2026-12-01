#!/usr/bin/env python3
"""CPU failure-boundary checks for frozen-head evidence."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_head_replay import calibration, receipt, summarize

class HeadReplay(unittest.TestCase):
    def test_receipt_rejects_missing_and_boolean_counters(self):
        for row in [{}, {'repetitions':True}, {'repetitions':1}]:
            with self.assertRaises(ValueError): receipt(row,{'repetitions':2})
        receipt({'repetitions':2},{'repetitions':2})

    def test_own_head_must_match_every_byte(self):
        calibration(b'abc',b'abc')
        for value in [b'abd',b'ab',b'abcd']:
            with self.assertRaises(ValueError): calibration(b'abc',value)

    def test_tied_rank_is_not_token_id_order(self):
        values=[0.0]*408
        values[69]=values[407]=3.0
        result=summarize(values)
        self.assertEqual(result['int_rank'],1)
        self.assertEqual(result['f_rank'],1)
        self.assertEqual(result['int_over_f'],0)
        self.assertEqual(result['top10_ids'][:2],[69,407])

if __name__=='__main__': unittest.main()
