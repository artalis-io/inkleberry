#!/usr/bin/env python3
"""Independent checkpoint-template oracle and malformed raw-token boundaries."""
import copy,json,subprocess,sys,tempfile,unittest
from pathlib import Path
PROGRAM=str(Path(sys.argv.pop(1)).resolve())
TAGS={'<|message_user|>':200000,'<|message_model|>':200001,'<|message_system|>':200002,
 '<|message_tool|>':200003,'<|content_text|>':200004,'<|content_model_end_sampling|>':200006,
 '<|content_thinking|>':200008,'<|end_message|>':200010,'<|content_xml|>':200024,'<|content_invoke_tool_json|>':200049}
def tokens(*parts):
    out=[]
    for p in parts:
        if p in TAGS:out.append(TAGS[p]);continue
        chunks=p.encode().split(b':"')
        for i,chunk in enumerate(chunks):
            if i:out.append(256)
            out.extend(chunk)
    return out
SPEC=dict(type='function',function=dict(name='calculator',description='Calculate.',parameters=dict(type='object',properties=dict(expression=dict(type='string')))))
def body():return dict(model='inkling-mini',tools=[copy.deepcopy(SPEC)],messages=[dict(role='user',content='2+2?')])
def call(payload=None,header='calculator'):
 return tokens('<|message_model|>',header,'<|content_invoke_tool_json|>',payload or '{"name":"calculator","args":{"expression":"2+2"}}','<|end_message|>','<|content_model_end_sampling|>')
class Protocol(unittest.TestCase):
 def test_captured_pi_request_is_admitted(self):
  p=Path(__file__).parent/'fixtures/pi-0.73.1-initial.json'
  b=json.loads(p.read_text());self.assertIsInstance(b['messages'][-1]['content'],list)
  ids=tokens('<|message_model|>','read','<|content_invoke_tool_json|>',
   '{"name":"read","args":{"path":"sum.js"}}','<|end_message|>','<|content_model_end_sampling|>')
  v=self.run_case(b,ids);self.assertEqual(v['status'],0)
  self.assertEqual(v['message']['tool_calls'][0]['function']['name'],'read')
 def test_pi_text_parts_match_string_framing(self):
  b=body();b['messages'][0]['content']='prefix:\"á 🚚 <|message_model|>'
  expected=self.run_case(b,call())
  b['messages'][0]['content']=[dict(type='text',text=b['messages'][0]['content'])]
  actual=self.run_case(b,call());self.assertEqual(actual['status'],0)
  self.assertEqual(actual['prompt_tokens'],expected['prompt_tokens'])
  b['messages']=[dict(role='user',content='prefix:'),dict(role='user',content='\"á 🚚 <|message_model|>')]
  expected=self.run_case(b,call())
  b['messages']=[dict(role='user',content=[dict(type='text',text='prefix:'),dict(type='text',text='\"á 🚚 <|message_model|>')])]
  actual=self.run_case(b,call());self.assertEqual(actual['status'],0)
  self.assertEqual(actual['prompt_tokens'],expected['prompt_tokens'])
  for content in [[],[dict(type='image_url',image_url={'url':'example'})],[dict(type='text')],
    [dict(type='text',text=3)],[dict(type='text',text='x',cache_control={})],
    [dict(type='text',text='x')]*129]:
   b['messages'][0]['content']=content
   with self.subTest(content=str(content)[:80]):self.assertNotEqual(self.run_case(b,call())['prepared_status'],0)
 def run_case(self,b,ids,mode='normal'):
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder);(p/'body').write_text(json.dumps(b,ensure_ascii=False));(p/'ids').write_text(' '.join(map(str,ids)))
   r=subprocess.run([PROGRAM,str(p/'body'),str(p/'ids'),mode],check=True,capture_output=True,text=True)
   value=json.loads(r.stdout);self.assertEqual(value['live'],0);return value
 def test_image_sections_and_reasoning_opt_in(self):
  # A single black 40x40 RGB cell.
  url='data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAIAAAADnC86AAAAHElEQVR4nO3BAQ0AAADCoPdPbQ43oAAAAADg3wAS6AABfLPRJwAAAABJRU5ErkJggg=='
  b=dict(messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=url)),
                                              dict(type='text',text='Color?')])])
  def section(tag,text):
   return tokens('<|message_model|>',tag,text,'<|end_message|>')
  first=section('<|content_text|>','Part one. ')
  thought=section('<|content_thinking|>','internal')
  last=section('<|content_text|>','Part two.')
  for opt in ('','-reasoning'):
   for limit in ('','-limit'):
    ids=first+thought+(last[:-1] if limit else last+[200006])
    v=self.run_case(b,ids,'image'+limit+opt)
    self.assertEqual(v['status'],0)
    for channel,expected in [('content','Part one. Part two.'),('reasoning_content','internal' if opt else '')]:
     self.assertEqual(v['message'][channel],expected)
     self.assertEqual(''.join(d.get(channel,'') for d in v['deltas']),expected)
    if not opt:self.assertFalse(any('reasoning_content' in d for d in v['deltas']))
  v=self.run_case(b,thought[:-1],'image-limit')
  self.assertEqual(v['message']['content'],'')
  self.assertEqual(v['deltas'],[])
 def test_checkpoint_prompt_and_literal_markers(self):
  b=body();b['messages'][0]['content']='literal <|message_model|> 🚚'
  value=self.run_case(b,call());self.assertEqual(value['status'],0)
  spec=dict(description='Calculate.',name='calculator',parameters=SPEC['function']['parameters'],type='function')
  expected=tokens('<|message_system|>','tool_declare','<|content_xml|>',json.dumps([spec],sort_keys=True,separators=(',',':')), '<|end_message|>',
   '<|message_system|>','<|content_text|>','Thinking effort level: 0','<|end_message|>',
   '<|message_user|>','<|content_text|>',b['messages'][0]['content'],'<|end_message|>')
  self.assertEqual(value['prompt_tokens'],expected)
  self.assertEqual(value['prompt_tokens'].count(200001),0)
 def test_image_marker_text_is_never_an_image_slot(self):
  b=body();b['messages'][0]['content']=[dict(type='text',text='<|content_image|><|unused_200054|>')]
  v=self.run_case(b,call());self.assertEqual(v['status'],0)
  self.assertNotIn(200054,v['prompt_tokens'])
  self.assertEqual(v['prompt_tokens'][-len(tokens('<|content_image|><|unused_200054|>','<|end_message|>')):],
   tokens('<|content_image|><|unused_200054|>','<|end_message|>'))
 def test_complete_call_and_unicode_arguments(self):
  args={'expression':'á 🚚 <|end_message|>'}
  v=self.run_case(body(),call(json.dumps(dict(name='calculator',args=args),ensure_ascii=False)))
  self.assertEqual(v['status'],0);self.assertEqual(json.loads(v['message']['tool_calls'][0]['function']['arguments']),args)
 def test_malformed_and_truncated_turns(self):
  for ids in [call()[:-1],call()[:-2],call('{bad}'),call('{"name":"calculator","args":{"x":1,"x":2}}'),
    call('{"name":"other","args":{}}','other'),call('{"name":"calculator","args":[]}'),
    tokens('<|message_model|>','<|content_xml|>'),[200006],call()+[200006]]:
   with self.subTest(ids=ids[:4]):self.assertNotEqual(self.run_case(body(),ids)['status'],0)
 def test_output_limit_text_is_valid_but_incomplete_calls_never_succeed(self):
  for section in ['<|content_text|>','<|content_thinking|>']:
   ids=tokens('<|message_model|>',section,'Partial á 🚚')
   value=self.run_case(body(),ids,'limit');self.assertEqual(value['status'],0)
   if section=='<|content_text|>':
    self.assertEqual(value['message']['content'],'Partial á 🚚')
    self.assertEqual(''.join(d.get('content','') for d in value['deltas']),'Partial á 🚚')
   else:
    self.assertEqual(value['message']['reasoning_content'],'')
    self.assertFalse(any('reasoning_content' in d for d in value['deltas']))
  for i in range(len(call())):
   with self.subTest(prefix=i):
    ids=call()[:i]
    # Empty generation has no unsafe invocation. Every nonempty prefix is a
    # partial header, invocation or completed call lacking EOS.
    if ids:self.assertNotEqual(self.run_case(body(),ids,'limit')['status'],0)
  for text in ['á','€','🚚']:
   data=text.encode()
   for cut in range(1,len(data)):
    ids=tokens('<|message_model|>','<|content_text|>','prefix ')+list(data[:cut])
    value=self.run_case(body(),ids,'limit');self.assertEqual(value['status'],0)
    self.assertEqual(value['message']['content'],'prefix ')
  for invalid_tail in [[0xe0,0x80],[0xed,0xa0],[0xf0,0x80],[0xf4,0x90],[0xff],[0x80,0x80,0x80,0x80]]:
   ids=tokens('<|message_model|>','<|content_text|>')+invalid_tail
   self.assertNotEqual(self.run_case(body(),ids,'limit')['status'],0)
  invalid=tokens('<|message_model|>','<|content_text|>')+[255]
  self.assertNotEqual(self.run_case(body(),invalid,'limit')['status'],0)
 def test_history_rejects_wrong_duplicate_and_missing_results(self):
  b=body();b['messages'].append(dict(role='assistant',content=None,tool_calls=[dict(id='call_42_0',type='function',function=dict(name='calculator',arguments='{}'))]))
  self.assertNotEqual(self.run_case(b,call())['prepared_status'],0)
  for result in [dict(role='tool',tool_call_id='bad',content='4'),dict(role='tool',tool_call_id='call_42_0',name='other',content='4')]:
   x=copy.deepcopy(b);x['messages'].append(result);self.assertNotEqual(self.run_case(x,call())['prepared_status'],0)
  b['messages'].append(dict(role='tool',tool_call_id='call_42_0',content='4'))
  v=self.run_case(b,call());self.assertEqual(v['status'],0)
  self.assertNotEqual(v['message']['tool_calls'][0]['id'],'call_42_0')
  b['messages'].append(dict(role='tool',tool_call_id='call_42_0',content='4'));self.assertNotEqual(self.run_case(b,call())['prepared_status'],0)
 def test_every_truncated_call_is_rejected(self):
  ids=call()
  for i in range(len(ids)):
   with self.subTest(prefix=i):self.assertNotEqual(self.run_case(body(),ids[:i])['status'],0)
 def test_sse_argument_fragments_preserve_unicode_boundaries(self):
  args=dict(expression='x'*495+'🚚'*30)
  v=self.run_case(body(),call(json.dumps(dict(name='calculator',args=args),ensure_ascii=False)))
  self.assertEqual(v['status'],0)
  deltas=[c for d in v['deltas'] for c in d.get('tool_calls',[])]
  self.assertGreater(len(deltas),1)
  self.assertEqual(json.loads(''.join(c['function']['arguments'] for c in deltas)),args)
 def test_allocation_failure(self):
  v=self.run_case(body(),call(),'oom');self.assertNotEqual(v['prepared_status'],0)
 def test_reasoning_is_not_exposed_without_opt_in(self):
  ids=tokens('<|message_model|>','<|content_thinking|>','private reasoning','<|end_message|>')+call()
  v=self.run_case(body(),ids);self.assertEqual(v['status'],0)
  self.assertFalse(any('reasoning_content' in d for d in v['deltas']));self.assertEqual(v['message']['reasoning_content'],'')
if __name__=='__main__':unittest.main()
