#!/usr/bin/env python3
"""Public counter CLI integration: real tokenizer and adapter, no model/GPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
PROGRAM=Path(sys.argv.pop(1)).resolve();BASE=Path(sys.argv.pop(1)).resolve()
TAGS={'message_user':200000,'message_model':200001,'message_system':200002,'message_tool':200003,
      'content_text':200004,'content_model_end_sampling':200006,'content_thinking':200008,
      'end_message':200010,'content_xml':200024,'content_invoke_tool_json':200049}


class Counter(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        tokenizer=json.loads(BASE.read_text())
        existing={t['content'] for t in tokenizer['added_tokens']}
        for name,id in TAGS.items():
            tag='<|'+name+'|>'
            if tag in existing:
                next(t for t in tokenizer['added_tokens'] if t['content']==tag)['id']=id
            else:tokenizer['added_tokens'].append(dict(tokenizer['added_tokens'][0],content=tag,id=id))
        self.tokenizer=self.root/'tokenizer.json';self.tokenizer.write_text(json.dumps(tokenizer))
        self.input=self.root/'input.json'
    def tearDown(self):self.temp.cleanup()
    def invoke(self,tools=True):
        return subprocess.run([str(PROGRAM),str(self.tokenizer),str(self.input),*(['--tools'] if tools else [])],capture_output=True,text=True,timeout=10)
    def body(self):
        return dict(model='inkling-mini',messages=[dict(role='user',content='árvíz hello')],
            tools=[dict(type='function',function=dict(name='lookup',parameters=dict(type='object',properties={})))])
    def test_complete_tool_template_ignores_json_whitespace_and_key_order(self):
        body=self.body();self.input.write_text(json.dumps(body));one=self.invoke()
        self.assertEqual(one.returncode,0,one.stderr);self.assertGreater(int(one.stdout),0)
        self.input.write_text(json.dumps(body,indent=2,sort_keys=True));two=self.invoke()
        self.assertEqual(two.returncode,0,two.stderr);self.assertEqual(one.stdout,two.stdout)
    def test_ordinary_mode_still_counts_user_chat(self):
        self.input.write_text('hello');result=self.invoke(False)
        self.assertEqual(result.returncode,0,result.stderr);self.assertGreater(int(result.stdout),0)
    def test_export_ids_matches_plain_count_and_template_boundaries(self):
        self.input.write_text('árvíz hello')
        counted=self.invoke(False);self.assertEqual(counted.returncode,0)
        result=subprocess.run([str(PROGRAM),str(self.tokenizer),str(self.input),'--ids'],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr);ids=json.loads(result.stdout)
        self.assertEqual(len(ids),int(counted.stdout));self.assertTrue(all(type(x) is int and x>=0 for x in ids))
        self.assertEqual(ids[0],TAGS['message_system']);self.assertEqual(ids[-2:],[TAGS['message_model'],TAGS['content_text']])
    def test_invalid_json_and_excessive_tool_input_never_publish_a_count(self):
        for value in ['{bad-json','x'*65537]:
            self.input.write_text(value);result=self.invoke()
            self.assertNotEqual(result.returncode,0);self.assertFalse(result.stdout)
    def test_invalid_mode_fails_without_tokenization(self):
        result=subprocess.run([str(PROGRAM),'absent','absent','--unknown'],capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertFalse(result.stdout)


if __name__=='__main__':unittest.main()
