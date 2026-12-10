#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from compare_vision_native_handoff import receipt,exact_replay,task_inputs
POLICY=json.loads((ROOT/'test/fixtures/vision-native-handoff-policy.json').read_text())
class Qualification(unittest.TestCase):
 def test_incomplete_or_wrong_profile_fails(self):
  good=dict(format_version=1,cleanup=True,cases=7,greedy_heads=[40]*7,teacher_forced=POLICY['teacher_forced'],semantic_tasks=3,mode=0,kv_format=0,**{k:POLICY[k] for k in ['vision_profile','handoff','golden_checks','cancellation_stages']})
  receipt(good,POLICY)
  for key,value in [('cleanup',False),('cases',6),('teacher_forced',[]),('semantic_tasks',2),('golden_checks',13),('cancellation_stages',2),('handoff','implicit'),('vision_profile','bf16'),('mode',1),('kv_format',99)]:
   bad=dict(good);bad[key]=value
   with self.assertRaises(ValueError,msg=key):receipt(bad,POLICY)
 def test_one_corrupt_vector_is_not_exact(self):
  c={(case,i,'state'):b'good' for case in [0,2] for i in range(68)}
  self.assertEqual(exact_replay(c,0,2),68)
  c[2,67,'state']=b'bad';self.assertEqual(exact_replay(c,0,2),67)
  del c[0,0,'state']
  with self.assertRaises(ValueError):exact_replay(c,0,2)
 def test_task_coverage_and_marker_contract(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);tasks=[]
   for name in POLICY['semantic_tasks']:
    ids=[40]+[200054]*512+[41];raw=(' '.join(map(str,[514,1,512,96]+ids))+'\n').encode();(root/(name+'.tokens')).write_bytes(raw)
    tasks.append(dict(name=name,prompt_tokens=514,span=1,sha256=hashlib.sha256(raw).hexdigest()))
   report=dict(format_version=1,image_case=12,image_tokens=512,tasks=tasks)
   def save(r): (root/'prompts.json').write_text(json.dumps(r))
   save(report);self.assertEqual(len(task_inputs(root,POLICY)),3)
   bad=copy.deepcopy(report);bad['tasks'][2]=bad['tasks'][0];save(bad)
   with self.assertRaises(ValueError):task_inputs(root,POLICY)
   save(report);raw=(root/'name.tokens').read_bytes().replace(b'514 1 512',b'514 0 512');(root/'name.tokens').write_bytes(raw)
   report['tasks'][0]['sha256']=hashlib.sha256(raw).hexdigest();report['tasks'][0]['span']=0;save(report)
   with self.assertRaises(ValueError):task_inputs(root,POLICY)
if __name__=='__main__':unittest.main()
