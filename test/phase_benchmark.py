#!/usr/bin/env python3
import hashlib
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_phases import grade,quality,prepare,COPY,KINDS,TARGETS,terminal_sample_error

class Phases(unittest.TestCase):
 def test_terminal_sample_requires_complete_successful_native_run(self):
  import subprocess
  process=Mock();process.wait.return_value=0
  self.assertTrue(terminal_sample_error(KeyError('VmRSS'),54,process))
  for error,n in [(KeyError('VmRSS'),53),(KeyError('other'),54),(RuntimeError('GPU failed'),54)]:self.assertFalse(terminal_sample_error(error,n,process))
  process.wait.return_value=1;self.assertFalse(terminal_sample_error(KeyError('VmRSS'),54,process))
  process.wait.side_effect=subprocess.TimeoutExpired('native',5);self.assertFalse(terminal_sample_error(KeyError('VmRSS'),54,process))
 def manifest(self):return dict(cases=[dict(kind=k,target=t,prompt_tokens=t or 900) for k in KINDS for t in TARGETS])
 def rows(self):
  return [dict(revision='phase-v1',kind=k,target=t,profile='fixed',run=r,warmup=r==0,
    prompt_tokens=t or 900,generated_tokens=600,input_sha256=hashlib.sha256(f'{k}/{t}'.encode()).hexdigest(),output_sha256='f'*64,
    setup_ns=10,prefill_ns=20,decode_ns=30,total_ns=60,first_token_ns=31,finish=1,replacements=0,drafts=200,accepted=100,steps=100,lookup_steps=0,content='test')
    for k in KINDS for t in TARGETS for r in range(6)]
 def checked(self,rows):
  with patch('benchmark_phases.quality',side_effect=lambda *args:dict(exact=True)):return grade(rows,self.manifest(),'fixed')
 def test_phase_rates_use_observed_phase_not_ttft(self):
  a=self.checked(self.rows());self.assertTrue(a['qualified']);c=a['cases'][0]
  self.assertEqual(c['prefill_tps']['p50'],900e9/20);self.assertEqual(c['decode_tps']['p50'],599e9/30)
 def test_phase_boundary_counter_type_and_identity_rejected(self):
  for key,value in [('prefill_ns',0),('total_ns',61),('first_token_ns',29),('setup_ns',True),('accepted',201),('input_sha256','bad')]:
   rows=self.rows();rows[0][key]=value
   with self.assertRaises(ValueError):self.checked(rows)
 def test_complete_repetitions_and_unchanged_input_required(self):
  for rows in [self.rows()[:-1],self.rows()[:-1]+[self.rows()[0]]]:
   with self.assertRaises(ValueError):self.checked(rows)
  rows=self.rows();rows[1]['input_sha256']='a'*64
  with self.assertRaises(ValueError):self.checked(rows)
 def test_short_truncated_and_replacement_outputs_are_not_qualified(self):
  for key,value in [('generated_tokens',511),('finish',0),('replacements',1)]:
   rows=self.rows();rows[0][key]=value;a=self.checked(rows);self.assertFalse(a['qualified']);self.assertIsNone(a['cases'][0]['decode_tps']);self.assertTrue(a['cases'][0]['diagnostic_decode_tps'])
 def test_exact_copy_and_complete_code(self):
  self.assertTrue(all(quality('copy',COPY).values()));self.assertFalse(all(quality('copy',COPY[:-1]).values()))
  code='\n'.join(f'int f{i:02d}(void) {{ return {i}; }}' for i in range(48))
  self.assertTrue(all(quality('code',code).values()));self.assertTrue(all(quality('code','```c\n'+code+'\n```').values()))
  for bad in [code.replace('return 47','return 46'),code+'\nint extra;',code.rsplit('\n',1)[0],'\n'.join(f'f{i:02d}: int f{i:02d}(void) {{ return {i}; }}' for i in range(48))]:self.assertFalse(all(quality('code',bad).values()))
 def test_prose_repetition_and_completeness(self):
  text='\n\n'.join(' '.join(f'word{n*80+i}' for i in range(80))+'.' for n in range(8))
  self.assertTrue(all(quality('prose',text).values()))
  self.assertFalse(all(quality('prose',('same repeated words '*200)+'.').values()))
 def test_preparation_deterministic_real_files_and_no_overwrite(self):
  def fake(counter,tokenizer,path):return 900+path.read_text().count('Background data record: cedar maple stone.')*8
  with tempfile.TemporaryDirectory() as d,patch('benchmark_phases.count',side_effect=fake):
   root=Path(d);one=prepare(None,None,root/'one');two=prepare(None,None,root/'two');self.assertEqual(one,two)
   self.assertEqual(len(one['cases']),9)
   for c in one['cases']:
    self.assertEqual(hashlib.sha256((root/'one'/c['file']).read_bytes()).hexdigest(),c['sha256'])
   with self.assertRaises(FileExistsError):prepare(None,None,root/'one')
if __name__=='__main__':unittest.main()
