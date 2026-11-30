#!/usr/bin/env python3
"""Independent acceptance-oracle tests, using trusted fixtures only."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from pi_oracles import ORACLES,PRELUDE,validate_diff,inventory,grade
CASES=json.loads((ROOT/'tools/pi/reliability_cases.json').read_text())['cases']
SOLUTIONS={
 'multi-file-repair':{'src/money.js':"export function cents(value) { if(!Number.isFinite(value)) throw new TypeError(); return Math.round(value*100); }",'src/cart.js':"import {cents} from './money.js'; export function cartTotal(items) { return items.reduce((n,i)=>n+cents(i.price)*i.quantity,0); }"},
 'feature-preservation':{'src/cart.js':"import {cents} from './money.js'; export function cartTotal(items,{discountPercent=0}={}) { if(typeof discountPercent!=='number'||!Number.isFinite(discountPercent)||discountPercent<0||discountPercent>100)throw new RangeError(); return Math.round(items.reduce((n,i)=>n+cents(i.price)*i.quantity,0)*(1-discountPercent/100)); }"},
 'failure-recovery':{'src/math.js':"export function multiply(a,b){return a*b;}"},
 'cancel-resume':{'src/cube.js':"export function cube(x){return x*x*x;}"}}
class Integrity(unittest.TestCase):
 def test_all_fixed_tasks_have_private_oracles(self):
  self.assertEqual({s['id'] for s in CASES},set(ORACLES));self.assertEqual(set(ORACLES),set(SOLUTIONS))
 def test_tests_and_package_cannot_be_changed(self):
  spec=CASES[0];files={k:v.encode() for k,v in spec['files'].items()}
  self.assertEqual(validate_diff(spec,files)['changed'],[])
  for name in ['package.json','test/basic.test.js']:
   bad=dict(files);bad[name]=b'overwritten'
   with self.assertRaises(ValueError):validate_diff(spec,bad)
  bad=dict(files);bad['output.txt']=b'x'
  with self.assertRaises(ValueError):validate_diff(spec,bad)
  bad=dict(files);del bad['src/cart.js']
  with self.assertRaises(ValueError):validate_diff(spec,bad)
 def test_symlinks_cannot_escape_grading(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);(root/'link').symlink_to('/etc/passwd')
   with self.assertRaises(ValueError):inventory(root)
   target=root/'target';target.mkdir();(target/'safe.js').write_text('export const x=1;')
   (root/'alias').symlink_to(target,target_is_directory=True)
   with self.assertRaises(ValueError):inventory(root/'alias',boundary=root)
   (target/'nested').mkdir()
   with self.assertRaises(ValueError):inventory(root/'alias/nested',boundary=root)
 @unittest.skipUnless(shutil.which('node'),'Node required for oracle execution; dedicated CI installs Node 22.22.0')
 def test_oracles_accept_correct_code_and_reject_seeded_bugs(self):
  for spec in CASES:
   for fixed in (False,True):
    with self.subTest(case=spec['id'],fixed=fixed),tempfile.TemporaryDirectory() as folder:
     root=Path(folder)
     for name,data in {**spec['files'],**(SOLUTIONS[spec['id']] if fixed else {})}.items():
      p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data)
     (root/'oracle.test.mjs').write_text(PRELUDE+ORACLES[spec['id']])
     p=subprocess.run([shutil.which('node'),'--test','oracle.test.mjs'],cwd=root,capture_output=True,text=True,timeout=10)
     self.assertEqual(p.returncode==0,fixed,p.stdout+p.stderr)
 @unittest.skipUnless(shutil.which('node'),'Node required')
 def test_claimed_success_does_not_replace_independent_tests(self):
  for fixed in (False,True):
   with self.subTest(fixed=fixed),tempfile.TemporaryDirectory() as folder:
    root=Path(folder);(root/'state/run').mkdir(parents=True)
    (root/'state/run/report.json').write_text(json.dumps({'client_passed':True,'cases':[dict(id=s['id'],client_passed=True) for s in CASES]}))
    for spec in CASES:
     for name,text in {**spec['files'],**(SOLUTIONS[spec['id']] if fixed else {})}.items():
      p=root/'project'/spec['id']/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
    def trusted(command,**kwargs):return subprocess.run(command[3:],**kwargs)
    result=grade(root,Path(shutil.which('node')),Path('unused-profile'),run_command=trusted)
    self.assertEqual(result['passed'],fixed)
    self.assertEqual(len(result['cases']),4)
    if fixed:
     self.assertFalse(grade(root,Path(shutil.which('node')),Path('unused-profile'),run_command=trusted,client_exit=1)['passed'])
     bad=json.loads((root/'state/run/report.json').read_text());bad['client_passed']=False;bad['infrastructure_error']='worker did not retire';(root/'state/run/report.json').write_text(json.dumps(bad))
     self.assertFalse(grade(root,Path(shutil.which('node')),Path('unused-profile'),run_command=trusted)['passed'])
 @unittest.skipUnless(shutil.which('node'),'Node required')
 def test_common_incorrect_discount_implementations_are_rejected(self):
  spec=next(s for s in CASES if s['id']=='feature-preservation')
  variants=["export function cartTotal(items, {discountPercent=0}={}) {return items.reduce((n,i)=>n+Math.round(cents(i.price)*i.quantity*(1-discountPercent/100)),0);}",
   "export function cartTotal(items, {discountPercent=0}={}) {if(items.length===0)return 0; if(!Number.isFinite(discountPercent)||discountPercent<0||discountPercent>100)throw new RangeError();return Math.round(items.reduce((n,i)=>n+cents(i.price)*i.quantity,0)*(1-discountPercent/100));}"]
  variants.append("export function cartTotal(items, options={}) { const discountPercent=options.discountPercent??0; if(typeof discountPercent!=='number'||!Number.isFinite(discountPercent)||discountPercent<0||discountPercent>100)throw new RangeError();return Math.round(items.reduce((n,i)=>n+cents(i.price)*i.quantity,0)*(1-discountPercent/100));}")
  for variant in variants:
   with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    for name,text in spec['files'].items():
     p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
    (root/'src/cart.js').write_text("import {cents} from './money.js';"+variant)
    (root/'oracle.test.mjs').write_text(PRELUDE+ORACLES[spec['id']])
    p=subprocess.run([shutil.which('node'),'--test','oracle.test.mjs'],cwd=root,capture_output=True,timeout=10)
    self.assertNotEqual(p.returncode,0)
if __name__=='__main__':unittest.main()
