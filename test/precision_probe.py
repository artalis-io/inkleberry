#!/usr/bin/env python3
import array
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_precision import validate,boundary
from compare_phase_reference import ids_hash

class Precision(unittest.TestCase):
 def setup_case(self):
  case=dict(which=0,kind='code',prompt=[5],prompt_sha256=ids_hash([5]),reference=dict(tokens=[5,2,200006],output_sha256=ids_hash([5,2,200006]),top10_by_step=[{},dict(index=1,ids=[2,1]+list(range(3,11)),logits=[1.0,.875]+[0.0]*8)]))
  row=dict(kind='precision-result',case=0,weight_mode=2,kv_format=1,graphs=True,runs=2,capture_preserved_output=True,prompt_tokens=1,prompt_sha256=case['prompt_sha256'],reference_sha256=case['reference']['output_sha256'],tokens=[5,1,200006],first_divergence=1,finish=1)
  return case,row
 def test_common_prefix_and_first_divergence_are_authoritative(self):
  case,row=self.setup_case();self.assertEqual(validate(row,case,2,1),1)
  for key,value in [('first_divergence',0),('first_divergence',True),('finish',0),('runs',1),('kv_format',0),('capture_preserved_output',False),('graphs',False),('prompt_sha256','bad')]:
   bad=dict(row,**{key:value})
   with self.assertRaises(ValueError):validate(bad,case,2,1)
 def test_no_divergence_requires_entire_reference_sequence(self):
  case,row=self.setup_case();row.update(tokens=case['reference']['tokens'],first_divergence=None)
  self.assertIsNone(validate(row,case,2,1))
  row['tokens']=row['tokens'][:-1]
  with self.assertRaises(ValueError):validate(row,case,2,1)
 def test_aligned_margin_and_rank_not_only_token_difference(self):
  case,row=self.setup_case();logits=array.array('f',[0.0])*200058;logits[1]=1.0;logits[2]=.75
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'case-0.logits.f32').write_bytes(logits.tobytes());result=boundary(row,case,root,root)
   self.assertEqual(result['native_margin_over_reference'],.25);self.assertEqual(result['reference_margin_over_native'],.125)
   self.assertEqual(result['reference_choice_native_rank'],2);self.assertEqual(result['native_choice_reference_rank_in_top10'],2)
   case['reference']['top10_by_step'][1]['logits'][1]=1.0
   tied=boundary(row,case,root,root);self.assertEqual(tied['native_choice_reference_rank_in_top10'],1);self.assertEqual(tied['reference_margin_over_native'],0)
   logits[3]=2;(root/'case-0.logits.f32').write_bytes(logits.tobytes())
   with self.assertRaises(ValueError):boundary(row,case,root,root)
 def test_truncated_logits_never_produce_a_comparison(self):
  case,row=self.setup_case()
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'case-0.logits.f32').write_bytes(b'bad')
   with self.assertRaises(ValueError):boundary(row,case,root,root)
if __name__=='__main__':unittest.main()
