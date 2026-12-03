#!/usr/bin/env python3
"""Reject false intervention/control receipts without a GPU or private weights."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_projection_intervention import intervention,control,reference_device


class Intervention(unittest.TestCase):
    def test_reference_device_requires_explicit_cross_gpu_opt_in(self):
        release=dict(completed=True,gpu_uuid='original')
        prior=dict(completed=True,gpu_uuid='original')
        self.assertEqual(reference_device(release,prior,'original'),'original')
        with self.assertRaises(ValueError):reference_device(release,prior,'second')
        self.assertEqual(reference_device(release,prior,'second','original'),'original')
        with self.assertRaises(ValueError):reference_device(release,dict(prior,gpu_uuid='third'),'second','original')
        with self.assertRaises(ValueError):reference_device(dict(release,completed=False),prior,'second','original')

    def test_intervention_identity_and_coverage(self):
        row=dict(kind='projection-intervention',mode='bf16',source_sha256='a'*64,
                 prefill_hook_calls=16,forward_hook_calls=10,
                 model_descriptors_unchanged=True,input='existing-fp16')
        intervention(row,'bf16','a'*64)
        for key,value in [('mode','none'),('source_sha256','b'*64),('prefill_hook_calls',0),
                          ('forward_hook_calls',True),('forward_hook_calls',-1),
                          ('model_descriptors_unchanged',False),('input','fp32')]:
            with self.assertRaises(ValueError):intervention(dict(row,**{key:value}),'bf16','a'*64)

    def test_noop_does_not_claim_intervention(self):
        row=dict(kind='projection-intervention',mode='none',source_sha256='',
                 prefill_hook_calls=0,forward_hook_calls=0,
                 model_descriptors_unchanged=True,input='existing-fp16')
        intervention(row,'none','a'*64)
        with self.assertRaises(ValueError):intervention(dict(row,forward_hook_calls=1),'none','a'*64)
        with self.assertRaises(ValueError):intervention(dict(row,source_sha256='a'*64),'none','a'*64)

    def test_replay_identity_distinct_from_bf16(self):
        row=dict(kind='projection-intervention',mode='nvfp4-replay',source_sha256='a'*64,
                 prefill_hook_calls=16,forward_hook_calls=10,
                 model_descriptors_unchanged=True,input='existing-fp16')
        intervention(row,'nvfp4-replay','a'*64)
        with self.assertRaises(ValueError):intervention(row,'bf16','a'*64)

    def test_controls_require_frozen_tokens_finish_and_unique_identity(self):
        row=dict(tokens=[1,2,200006],finish=1);case=dict(kind='code')
        prior=dict(rows=[dict(weight='nvfp4',kv='fp8',case='code',native=copy.deepcopy(row))])
        control(row,case,prior,'nvfp4')
        for bad in [dict(row,tokens=[1,3,200006]),dict(row,finish=0)]:
            with self.assertRaises(ValueError):control(bad,case,prior,'nvfp4')
        with self.assertRaises(ValueError):control(row,case,prior,'exact')
        prior['rows']*=2
        with self.assertRaises(ValueError):control(row,case,prior,'nvfp4')


if __name__=='__main__':unittest.main()
