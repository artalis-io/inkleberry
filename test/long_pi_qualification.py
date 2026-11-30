#!/usr/bin/env python3
"""Read/reopen evidence must establish real history and full tool-result retention."""
import copy
import json
from pathlib import Path
import sys
import shutil
import subprocess
import tempfile
from unittest.mock import patch
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from grade_long_pi import fixture,verify_case,grade

SPEC=dict(id='test',seed=935,filler_chars=200,minimum_tokens=100,a='first-secret',b='second-secret')


def evidence():
    value=fixture(SPEC)
    call=dict(type='toolCall',id='call-1',name='read',arguments=dict(path='records.txt'))
    first=[dict(role='user',content=[dict(type='text',text='Read records')]),
        dict(role='assistant',content=[call],stopReason='toolUse'),
        dict(role='toolResult',toolName='read',toolCallId='call-1',isError=False,content=[dict(type='text',text=value)]),
        dict(role='assistant',stopReason='stop',content=[dict(type='text',text=SPEC['a'])])]
    final=copy.deepcopy(first)+[dict(role='user',content=[dict(type='text',text='Recall')]),
        dict(role='assistant',stopReason='stop',content=[dict(type='text',text=json.dumps(dict(RECORD_A=SPEC['a'],RECORD_B=SPEC['b'])))])]
    tool=dict(type='function',function=dict(name='read'))
    start=[dict(role='user',content='Read')]
    called=start+[dict(role='assistant',content=None,tool_calls=[dict(id='call-1',function=dict(name='read',arguments='{"path":"records.txt"}'))]),
        dict(role='tool',tool_call_id='call-1',content=value)]
    requests=[dict(tools=[tool],messages=start),dict(tools=[tool],messages=called),
        dict(tools=[tool],messages=called+[dict(role='assistant',content=SPEC['a']),dict(role='user',content='Recall')])]
    http=[dict(status=200,request_id='req-test-'+str(i)) for i in range(3)]
    return first,final,requests,http,value


class LongPi(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'Node required for independent fixture parity')
    def test_native_js_fixture_matches_independent_python_definition(self):
        module=(Path(__file__).resolve().parents[1]/'tools/pi/long_context_fixture.mjs').as_uri()
        script='const {fixture}=await import('+json.dumps(module)+'); console.log(JSON.stringify(fixture(JSON.parse(process.argv[1]))));'
        actual=subprocess.check_output(['node','--input-type=module','-e',script,json.dumps(SPEC)],text=True)
        self.assertEqual(json.loads(actual),fixture(SPEC))
    def test_client_claim_cannot_replace_context_usage_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);folder=output/'state/run/test';folder.mkdir(parents=True)
            data=output/'project/test';data.mkdir(parents=True)
            first,final,req,http,value=evidence()
            for message in first+final:
                if message['role']=='assistant':message['usage']=dict(input=200,cacheRead=0)
            (data/'records.txt').write_text(value)
            (folder/'first-messages.json').write_text(json.dumps(first));(folder/'reopened-messages.json').write_text(json.dumps(final))
            for name,records in [('requests',req),('http',http)]:
                (folder/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
            (output/'state/run/report.json').write_text(json.dumps(dict(passed=True,cases=[dict(id='test',passed=True)])))
            spec_file=output/'specs.json';spec_file.write_text(json.dumps(dict(cases=[SPEC])))
            with patch('grade_long_pi.SPECS',spec_file),patch('grade_long_pi.subprocess.check_output',return_value='200'):
                self.assertTrue(grade(output,Path('not-executed'),Path('not-executed'),0)['passed'])
                self.assertFalse(grade(output,Path('not-executed'),Path('not-executed'),1)['passed'])
                spec_file.write_text(json.dumps(dict(cases=[dict(SPEC,minimum_tokens=300)])))
                self.assertFalse(grade(output,Path('not-executed'),Path('not-executed'),0)['passed'])
            spec_file.write_text(json.dumps(dict(cases=[SPEC])))
            with patch('grade_long_pi.SPECS',spec_file),patch('grade_long_pi.subprocess.check_output',return_value='201'):
                self.assertFalse(grade(output,Path('not-executed'),Path('not-executed'),0)['passed'])

    def test_good_history(self):self.assertEqual(len(verify_case(SPEC,*evidence())),3)
    def test_reject_wrong_answer_or_reopened_history(self):
        for mutate in [lambda f:f[-1]['content'][0].update(text='{"RECORD_A":"wrong","RECORD_B":"second-secret"}'),
                       lambda f:f[0]['content'][0].update(text='rewritten'),
                       lambda f:f[-1].update(stopReason='length')]:
            first,final,req,http,value=evidence();mutate(final)
            with self.assertRaises(ValueError):verify_case(SPEC,first,final,req,http,value)
    def test_reject_fake_truncated_repeated_and_uncorrelated_reads(self):
        for mutate in [lambda f:f[2]['content'][0].update(text='truncated'),lambda f:f[2].update(toolCallId='wrong'),
                       lambda f:f.append(copy.deepcopy(f[2])),lambda f:f[2].update(isError=True)]:
            first,final,req,http,value=evidence();mutate(final)
            with self.assertRaises(ValueError):verify_case(SPEC,first,final,req,http,value)
    def test_reject_hidden_retry_missing_id_http_error_and_rewritten_wire_history(self):
        for mode in range(4):
            first,final,req,http,value=evidence()
            if mode==0:req.append(req[-1])
            if mode==1:http[1]['request_id']=''
            if mode==2:http[1]['status']=503
            if mode==3:req[-1]['messages']=req[-1]['messages'][1:]
            with self.assertRaises(ValueError):verify_case(SPEC,first,final,req,http,value)
    def test_fixture_is_deterministic_and_has_two_unique_records(self):
        value=fixture(SPEC)
        self.assertEqual(value,fixture(SPEC));self.assertEqual(value.count('RECORD_A='),1);self.assertEqual(value.count('RECORD_B='),1)


if __name__=='__main__':unittest.main()
