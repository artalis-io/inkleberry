#!/usr/bin/env python3
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from precision_tradeoff import validate,quality,grade,prompt,prepare,COPY,NEEDLES,JSON_EXPECTED,KINDS,TARGETS,terminal_sample_error,code_check,REFERENCE_CODE,compare_profiles
from compare_phase_reference import ids_hash

class Tradeoff(unittest.TestCase):
 def manifest(self):return dict(revision='precision-tradeoff-v1',cases=[dict(kind=k,target=t,prompt_tokens=t or 100,input_sha256=hashlib.sha256(f'{k}/{t}'.encode()).hexdigest()) for k in KINDS for t in TARGETS])
 def rows(self):
  rows=[]
  for case in self.manifest()['cases']:
   for r in range(6):
    rows.append(dict(**{k:case[k] for k in ['kind','target','prompt_tokens','input_sha256']},run=r,warmup=r==0,
      revision='precision-tradeoff-v1',profile='ar',weight_mode=2,kv_format=1,graphs=True,generated_tokens=3,
      tokens=[1,2,200006],output_sha256=ids_hash([1,2,200006]),content='test',content_sha256=hashlib.sha256(b'test').hexdigest(),
      setup_ns=10,prefill_ns=20,decode_ns=30,total_ns=60,first_token_ns=31,itl_ns=[3,4],finish=1,replacements=0,drafts=0,accepted=0,steps=0,lookup_steps=0))
  return rows
 def test_terminal_telemetry_race_requires_complete_success(self):
  from unittest.mock import Mock
  import subprocess
  process=Mock();process.wait.return_value=0
  self.assertTrue(terminal_sample_error(KeyError('VmRSS'),72,process))
  for error,n in [(KeyError('VmRSS'),71),(KeyError('other'),72),(RuntimeError('GPU'),72)]:self.assertFalse(terminal_sample_error(error,n,process))
  process.wait.return_value=1;self.assertFalse(terminal_sample_error(KeyError('VmRSS'),72,process))
  process.wait.side_effect=subprocess.TimeoutExpired('native',5);self.assertFalse(terminal_sample_error(KeyError('VmRSS'),72,process))
 def test_sandbox_preserves_signature_check_and_cleanup_on_timeout(self):
  import subprocess
  from unittest.mock import Mock
  commands=[]
  def fake(command,**kwargs):
   commands.append(command)
   if command[1]=='run':raise subprocess.TimeoutExpired(command,30)
   return Mock(returncode=0)
  with tempfile.TemporaryDirectory() as tmp,patch('precision_tradeoff.sandbox_output',side_effect=lambda command:fake(command)),patch('precision_tradeoff.subprocess.run',side_effect=fake):
   root=Path(tmp)/'code';result=code_check(REFERENCE_CODE,'sha256:test',root)
   text=(root/'answer.c').read_text()
   self.assertIn('int is_nondecreasing(const int*,size_t);',text)
   self.assertFalse(result['compiled_and_executed'])
  self.assertIn('--network=none',commands[0]);self.assertIn('--read-only',commands[0])
  self.assertEqual(commands[-1][:3],['docker','rm','-f'])
 @unittest.skipUnless(os.name=='posix','Native runner requires Linux selectable pipes')
 def test_sandbox_capture_bounds_stdout_stderr_and_timeout(self):
  import subprocess
  from precision_tradeoff import sandbox_output
  status,output=sandbox_output([sys.executable,'-c','import sys; print("ok"); print("err",file=sys.stderr)'])
  self.assertEqual(status,0);self.assertEqual(set(output.splitlines()),{'ok','err'})
  for stream in ['stdout','stderr']:
   with self.subTest(stream=stream),self.assertRaises(ValueError):
    sandbox_output([sys.executable,'-c',f'import sys; sys.{stream}.write("x"*131072)'])
  with self.assertRaises(subprocess.TimeoutExpired):
   sandbox_output([sys.executable,'-c','import time; time.sleep(10)'],timeout=.1)
 def test_sandbox_overflow_rejects_grade_and_removes_container(self):
  from unittest.mock import Mock
  with tempfile.TemporaryDirectory() as tmp,patch('precision_tradeoff.sandbox_output',side_effect=ValueError('output limit')),patch('precision_tradeoff.subprocess.run',return_value=Mock(returncode=0)) as cleanup:
   root=Path(tmp)/'code';self.assertFalse(code_check(REFERENCE_CODE,'sha256:test',root)['compiled_and_executed'])
   self.assertIn('output limit',(root/'compiler.log').read_text())
   self.assertEqual(cleanup.call_args.args[0][:3],['docker','rm','-f'])
 def test_speed_ratios_require_quality_and_identical_token_work(self):
  def cases():return [dict(kind=k,target=t,prompt_tokens=t or 100,qualified=True,output_hashes=['a'*64],decode_tps=dict(p50=100)) for k in KINDS for t in TARGETS]
  profiles={m:dict(cases=cases()) for m in ['nvfp4','fp8','exact']}
  profiles['fp8']['cases'][0]['decode_tps']['p50']=200
  self.assertEqual(compare_profiles(profiles)[0]['matched_decode_ratio_to_nvfp4']['fp8'],2)
  profiles['fp8']['cases'][0]['output_hashes']=['b'*64]
  self.assertIsNone(compare_profiles(profiles)[0]['matched_decode_ratio_to_nvfp4']['fp8'])
  profiles['fp8']['cases'][0]['output_hashes']=['a'*64];profiles['fp8']['cases'][0]['qualified']=False
  self.assertIsNone(compare_profiles(profiles)[0]['matched_decode_ratio_to_nvfp4']['fp8'])
  profiles['exact']['cases'].pop()
  with self.assertRaises(ValueError):compare_profiles(profiles)
 def test_spot_mode_cannot_weaken_full_matrix_validation(self):
  from unittest.mock import Mock
  rows=[r for r in self.rows() if (r['kind'],r['target'])==('copy',8192)]
  validate(rows,self.manifest(),'nvfp4',single_case=True)
  with self.assertRaises(ValueError):validate(rows,self.manifest(),'nvfp4')
  with self.assertRaises(ValueError):validate(rows[:-1],self.manifest(),'nvfp4',single_case=True)
  process=Mock();process.wait.return_value=0
  self.assertTrue(terminal_sample_error(KeyError('VmRSS'),6,process,6))
  self.assertFalse(terminal_sample_error(KeyError('VmRSS'),6,process))
 def test_valid_complete_matrix(self):validate(self.rows(),self.manifest(),'nvfp4')
 def test_no_missing_or_duplicate_repetitions(self):
  for rows in [self.rows()[:-1],self.rows()[:-1]+[self.rows()[0]]]:
   with self.assertRaises(ValueError):validate(rows,self.manifest(),'nvfp4')
 def test_configuration_identity_and_accounting_fail_closed(self):
  for key,value in [('weight_mode',1),('kv_format',0),('graphs',False),('warmup',1),('generated_tokens',True),('input_sha256','bad'),('tokens',[2,1,200006]),('content','changed'),('accepted',1),('total_ns',59),('first_token_ns',29),('itl_ns',[True,4]),('itl_ns',[50,50])]:
   rows=self.rows();rows[0][key]=value
   with self.subTest(key=key),self.assertRaises(ValueError):validate(rows,self.manifest(),'nvfp4')
 def test_json_types_values_duplicates_and_fences(self):
  self.assertTrue(all(quality('json',json.dumps(JSON_EXPECTED)).values()))
  wrong=copy.deepcopy(JSON_EXPECTED);wrong[0]['count']=True
  for value in [json.dumps(wrong),'```json\n'+json.dumps(JSON_EXPECTED)+'\n```','[{"station":"S01","station":"S02"}]',json.dumps(JSON_EXPECTED[:-1])]:self.assertFalse(all(quality('json',value).values()))
 def test_retrieval_exact_and_needles_distributed(self):
  self.assertTrue(all(quality('copy',COPY).values()))
  self.assertFalse(all(quality('copy',COPY.lower()).values()))
  text=prompt('copy',120)
  positions=[text.index(k+'='+v) for k,v in NEEDLES.items()]
  self.assertGreater(max(positions)-min(positions),len(text)*.6)
  self.assertEqual(len([v for v in NEEDLES.values() if v in text]),12)
 def test_prose_length_order_and_repetition(self):
  topics=['ferry dock','lighthouse','fish market','repair workshop','storm clouds','evening departure']
  paragraphs=[t+' '+ ' '.join(f'word{n}_{i}' for i in range(78))+'.' for n,t in enumerate(topics)]
  text='\n\n'.join(paragraphs)
  self.assertTrue(all(quality('prose',text).values()))
  self.assertFalse(all(quality('prose','\n\n'.join(reversed(paragraphs))).values()))
  self.assertFalse(all(quality('prose','\n\n'.join(t+' short.' for t in topics)).values()))
 def test_failed_quality_cannot_publish_qualified_speed(self):
  rows=self.rows()
  with tempfile.TemporaryDirectory() as tmp,patch('precision_tradeoff.code_check',return_value=dict(compiled_and_executed=False)):
   result=grade(rows,self.manifest(),'nvfp4','unused',Path(tmp))
  self.assertEqual(result['passed_cases'],0)
  self.assertTrue(all(r['decode_tps'] is None for r in result['cases']))
  self.assertEqual(result['cases'][0]['diagnostic_decode_tps']['p50'],2e9/30)
 def test_preparation_deterministic_frozen_and_no_overwrite(self):
  def fake(counter,tokenizer,path):
   self.assertLessEqual(path.stat().st_size,1024*1024)
   return 100+path.read_text().count('Archive weather record:')*13
  def token_ids(command,**kwargs):return json.dumps([1]*fake(None,None,Path(command[2]))).encode()
  with tempfile.TemporaryDirectory() as tmp,patch('precision_tradeoff.count',side_effect=fake),patch('precision_tradeoff.subprocess.check_output',side_effect=token_ids):
   root=Path(tmp);one=prepare(None,None,root/'one');two=prepare(None,None,root/'two')
   self.assertEqual(one,two);self.assertEqual(len(one['cases']),12)
   for case in one['cases']:
    self.assertEqual(hashlib.sha256((root/'one'/case['file']).read_bytes()).hexdigest(),case['sha256'])
   with self.assertRaises(FileExistsError):prepare(None,None,root/'one')

if __name__=='__main__':unittest.main()
