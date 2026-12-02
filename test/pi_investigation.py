#!/usr/bin/env python3
"""Replay capture parsing and non-mutating ablation controls; no GPU."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from investigate_pi import normalize,variants,follow_read,captured_recovery

class Investigation(unittest.TestCase):
 def test_streamed_arguments_and_volatile_ids(self):
  def stream(identity):
   frames=[dict(id=identity,choices=[dict(delta={'tool_calls':[dict(index=0,id=identity,function=dict(name='edit',arguments='{"path":'))]},finish_reason=None)]),
    dict(choices=[dict(delta={'tool_calls':[dict(index=0,function=dict(arguments='"a.js"}'))]},finish_reason='tool_calls')]),
    dict(choices=[],usage=dict(prompt_tokens=12,completion_tokens=6))]
   return ''.join('data: '+json.dumps(f)+'\n\n' for f in frames).encode()+b'data: [DONE]\n\n'
  a=normalize(200,stream('one'));b=normalize(200,stream('two'))
  self.assertEqual(a,b);self.assertEqual(a['calls'],[dict(name='edit',args={'path':'a.js'})]);self.assertTrue(a['done'])
 def test_error_and_missing_terminal_are_not_successes(self):
  error=normalize(503,b'{"error":{"message":"Response budget exceeded"}}');self.assertEqual(error['http_status'],503)
  v=normalize(200,b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n');self.assertFalse(v['done']);self.assertIsNone(v['finish'])
 def test_variants_preserve_corpus_and_remove_only_cancelled_instruction(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder)
   body=dict(model='inkling-mini',max_tokens=1024,messages=[dict(role='system',content='coding'),dict(role='user',content='Do not call tools yet. Old discussion.'),dict(role='user',content='Fix cube.')],tools=[])
   for name in ['failure-recovery','cancel-resume']:
    (root/name).mkdir();(root/name/'requests.jsonl').write_text(json.dumps(body)+'\n')
   original=copy.deepcopy(body);v=dict(variants(root))
   self.assertEqual(json.loads((root/'cancel-resume/requests.jsonl').read_text()),original)
   self.assertEqual(v['resume-stripped-2048']['messages'],[body['messages'][0],body['messages'][2]])
   self.assertEqual(v['resume-captured-1024'],original)
   self.assertEqual(v['resume-captured-2048']['messages'],original['messages'])
   self.assertEqual(v['recovery-after-barrier'],v['recovery-captured-2048'])
   self.assertEqual(len(variants(root,cold=True)),3)
   tail=dict(variants(root,tail=True));self.assertEqual(len(tail),3)
   self.assertIn('PI_CONTROL_827',tail['recovery-tail-canary']['messages'][-1]['content'])
   self.assertEqual(len(tail['recovery-condensed-state']['messages']),2)
 def test_exact_captured_turns_preserve_budget_history_and_tools(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);(root/'failure-recovery').mkdir()
   body=dict(model='inkling-mini',max_tokens=1024,stream=True,
    messages=[dict(role='user',content='repair')],tools=[dict(type='function')])
   path=root/'failure-recovery/requests.jsonl'
   path.write_text(json.dumps(body)+'\n'+json.dumps(dict(body,max_tokens=64))+'\n')
   before=path.read_bytes();selected=captured_recovery(root,[1,0])
   self.assertEqual(selected,[('recovery-turn-1',dict(body,max_tokens=64)),('recovery-turn-0',body)])
   selected[0][1]['messages'].clear()
   self.assertEqual(captured_recovery(root,[1])[0][1]['messages'],body['messages'])
   self.assertEqual(path.read_bytes(),before)
   for invalid in [[],[-1],[2],[0,0],[True]]:
    with self.subTest(indices=invalid),self.assertRaises(ValueError):captured_recovery(root,invalid)
 def test_counterfactual_followup_only_replays_known_read_bytes(self):
  body={'messages':[{'role':'user','content':'fix'}, {'role':'assistant','tool_calls':[{'id':'old','function':{'name':'bash','arguments':'{"command":"cat src/math.js"}'}}]}, {'role':'tool','tool_call_id':'old','content':'unchanged source'}]}
  value=dict(calls=[dict(name='bash',args=dict(command='cat src/math.js'))],text='')
  follow=follow_read(body,value,1)
  self.assertEqual(follow['messages'][-1]['content'],'unchanged source')
  self.assertEqual(len(body['messages']),3)
  self.assertEqual(follow['messages'][-2]['tool_calls'][0]['id'],follow['messages'][-1]['tool_call_id'])
  wrong=copy.deepcopy(body);wrong['messages'][-1]['tool_call_id']='unrelated'
  with self.assertRaises(ValueError):follow_read(wrong,value,1)
  self.assertIsNone(follow_read(body,dict(calls=[dict(name='bash',args=dict(command='rm unknown'))]),1))
if __name__=='__main__':unittest.main()
