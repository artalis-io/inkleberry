#!/usr/bin/env python3
"""Independent acceptance checks for real long-context tool conversations."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_long_tools import decode_response,validate_turn


class LongTools(unittest.TestCase):
    def usage(self):return dict(prompt_tokens=8192,completion_tokens=20)
    def call(self,args='{"id":"ORDER-A-935"}'):
        return dict(role='assistant',content=None,tool_calls=[dict(id='call-1',type='function',
            function=dict(name='lookup_record',arguments=args))])
    def test_good_collected_and_function_arguments(self):
        message=self.call()
        data=json.dumps(dict(choices=[dict(message=message,finish_reason='tool_calls')],usage=self.usage()))
        parsed,finish,usage=decode_response(200,{'x-request-id':'req-test-1'},data,False)
        self.assertEqual(validate_turn(parsed,finish,usage,8192,record_id='ORDER-A-935')['id'],'call-1')
    def test_reject_wrong_extra_and_duplicate_arguments(self):
        for args in ['{"id":"wrong"}','{"id":"ORDER-A-935","extra":1}',
                     '{"id":"wrong","id":"ORDER-A-935"}','[]']:
            with self.subTest(args=args),self.assertRaises(ValueError):
                validate_turn(self.call(args),'tool_calls',self.usage(),8192,record_id='ORDER-A-935')
    def test_reject_errors_missing_identity_incomplete_final_or_wrong_usage(self):
        for status,headers in [(503,{'x-request-id':'req-x'}),(200,{})]:
            with self.assertRaises(ValueError):decode_response(status,headers,'{}',False)
        for finish in ['length','tool_calls']:
            with self.assertRaises(ValueError):validate_turn(dict(content='answer'),finish,self.usage(),8192,answer='answer')
        with self.assertRaises(ValueError):validate_turn(dict(content='wrong'),'stop',self.usage(),8192,answer='answer')
        with self.assertRaises(ValueError):validate_turn(self.call(),'tool_calls',self.usage(),8193,record_id='ORDER-A-935')
    def stream(self,changed=False):
        chunks=[dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,id='call-1',type='function',function=dict(name='lookup_record',arguments='{"id":'))]),finish_reason=None)]),
                dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,**({'id':'changed'} if changed else {}),function=dict(arguments='"ORDER-A-935"}'))]),finish_reason=None)]),
                dict(choices=[dict(delta={},finish_reason='tool_calls')]),dict(choices=[],usage=self.usage())]
        return ''.join('data: '+json.dumps(x)+'\n\n' for x in chunks)+'data: [DONE]\n\n'
    def test_fragmented_stream_preserves_identity_arguments_and_terminal(self):
        m,f,u=decode_response(200,{'x-request-id':'req-x'},self.stream(),True)
        self.assertEqual(validate_turn(m,f,u,8192,record_id='ORDER-A-935')['id'],'call-1')
        for raw in [self.stream(True),self.stream().replace('data: [DONE]',''),self.stream()+'data: [DONE]\n',
                    'data: {"error":{"code":"incomplete_generation"}}\n\ndata: [DONE]\n']:
            with self.assertRaises(ValueError):decode_response(200,{'x-request-id':'req-x'},raw,True)


if __name__=='__main__':unittest.main()
