#!/usr/bin/env python3
"""CPU-only lifecycle faults and independent scorer calibration; never model code."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from selective_cases import TASKS,HEADERS,REFERENCE,harness
from qualify_selective_http import frozen,pi_receipt,provider_environment
import hashlib,json
BINARY=Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 and not sys.argv[1].startswith('-') else None


class Selective(unittest.TestCase):
 def test_synthetic_provider_lifecycle(self):
  if BINARY is None:self.skipTest('No compiled stub client')
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'synthetic.bf16'
   with p.open('wb') as f:f.truncate(6552*2304*2)
   result=subprocess.run([str(BINARY),str(p)],capture_output=True,text=True,timeout=60)
   self.assertEqual(result.returncode,0,result.stderr)

 @unittest.skipIf(sys.platform=='win32','Trusted oracle calibration uses POSIX compiler; mandatory Linux coverage')
 def test_independent_reference_implementations(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   compiler=shlex.split(os.environ.get('CC','cc'))
   for kind in TASKS:
    with self.subTest(kind=kind):
     a=root/'reference.c';b=root/'check.c';program=root/'check'
     a.write_text(HEADERS+REFERENCE[kind]+'\n');b.write_text(harness(kind))
     subprocess.run([*compiler,'-std=c11','-O2','-Wall','-Wextra','-Werror','-pedantic',str(a),str(b),'-o',str(program)],check=True,capture_output=True,timeout=30)
     r=subprocess.run([str(program)],capture_output=True,text=True,timeout=5)
     self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(r.stdout.strip(),'IFN_SELECTIVE_OK')

 @unittest.skipIf(sys.platform=='win32','POSIX trusted mutant; mandatory Linux coverage')
 def test_semantically_wrong_but_compiling_program_fails(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);a=root/'wrong.c';b=root/'check.c';program=root/'check'
   a.write_text(HEADERS+'int sum_i32_checked(const int*a,size_t n,int*out){(void)a;(void)n;(void)out;return 0;}')
   b.write_text(harness('sum'))
   subprocess.run([*shlex.split(os.environ.get('CC','cc')),'-std=c11','-O2','-Wall','-Wextra','-Werror',str(a),str(b),'-o',str(program)],capture_output=True,check=True,timeout=30)
   self.assertNotEqual(subprocess.run([str(program)],capture_output=True,timeout=5).returncode,0)

 def test_frozen_input_mutations_fail(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);cases=[]
   for kind in TASKS:
    for target in [0,8192]:
     entry=dict(task=kind,target=target,prompt_tokens=target or 64)
     for field,hashfield in [('file','sha256'),('harness','harness_sha256'),('reference','reference_sha256')]:
      name=f'{kind}-{target}-{field}.txt';(root/name).write_text('fixture')
      entry[field]=name;entry[hashfield]=hashlib.sha256(b'fixture').hexdigest()
     cases.append(entry)
   manifest=dict(version=1,repetitions=2,max_tokens=2048,context_tokens=65536,cases=cases)
   p=root/'manifest.json';p.write_text(json.dumps(manifest));frozen(root)
   (root/cases[0]['file']).write_text('corrupted')
   with self.assertRaises(ValueError):frozen(root)
   (root/cases[0]['file']).write_text('fixture')
   manifest['cases'][0]['file']='../escape';p.write_text(json.dumps(manifest))
   with self.assertRaises(ValueError):frozen(root)
   manifest['cases'][0]['file']='lower_bound-0-file.txt';manifest['cases'][0]['prompt_tokens']=True;p.write_text(json.dumps(manifest))
   with self.assertRaises(ValueError):frozen(root)

 def test_real_client_disposition_cannot_hide_failures(self):
  value=dict(executed=True,cancel_policy='preserve',suites={k:dict(exit=0,passed=True,report_sha256='a'*64) for k in ['smoke','reliability']})
  self.assertTrue(pi_receipt(value)['all_passed'])
  value['suites']['reliability'].update(exit=1,passed=False)
  self.assertFalse(pi_receipt(value)['all_passed'])
  value['suites']['reliability']['passed']=True
  with self.assertRaises(ValueError):pi_receipt(value)
  with self.assertRaises(ValueError):pi_receipt(dict(executed=False,suites={}))

 @unittest.skipIf(sys.platform=='win32','POSIX trusted compiler; mandatory Linux coverage')
 def test_wrong_abi_is_rejected_even_when_values_match(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);answer=root/'wrong.c'
   code='unsigned long gcd_unsigned(unsigned a,unsigned b){while(b){unsigned t=a%b;a=b;b=t;}return a;}\n'
   answer.write_text(HEADERS+code+harness('gcd').split('int main(void)')[0])
   r=subprocess.run([*shlex.split(os.environ.get('CC','cc')),'-std=c11','-Wall','-Werror','-c',str(answer),'-o',str(root/'wrong.o')],capture_output=True,timeout=30)
   self.assertNotEqual(r.returncode,0)

 def test_diagnostic_server_supplies_verified_artifact_contract(self):
  from precision_tradeoff import PINNED
  original=dict(INKLEBERRY_API_KEY_FILE='private-path',INKLEBERRY_TOKENIZER_SHA256='stale')
  resolved=provider_environment(original,'bf16',Path('/external/operands'))
  self.assertEqual(original['INKLEBERRY_TOKENIZER_SHA256'],'stale')
  self.assertEqual(resolved['INKLEBERRY_TOKENIZER_SHA256'],PINNED['tokenizer.json'])
  self.assertEqual(resolved['INKLEBERRY_WEIGHTS_SHA256'],PINNED['model-00001-of-00001.safetensors'])
  self.assertEqual(resolved['INKLEBERRY_API_KEY_FILE'],'private-path')
  self.assertEqual(resolved['INKLEBERRY_TEST_PROJECTION_MODE'],'bf16')

 def test_frozen_generators_are_reproducible(self):
  for kind in TASKS:self.assertEqual(harness(kind),harness(kind))
  with self.assertRaises(ValueError):harness('unknown')


if __name__=='__main__':unittest.main()
