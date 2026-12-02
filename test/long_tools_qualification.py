#!/usr/bin/env python3
"""Independent acceptance checks for real long-context tool conversations."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_long_tools import decode_response,validate_turn,server_launch,artifact_identities,campaign


class LongTools(unittest.TestCase):
    def test_native_launch_uses_paired_service_contract_and_private_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);server=root/'server';server.write_bytes(b'fixture-executable')
            provider=root/'provider';provider.write_bytes(b'fixture-provider')
            output=root/'receipt';output.mkdir()
            args=SimpleNamespace(output=output,server=server,provider=provider,model=root,profile='ar')
            with patch.dict('qualify_long_tools.os.environ',{'INKLEBERRY_API_KEY':'must-not-propagate'}):
                command,env=server_launch(args,'fixture-secret')
            self.assertEqual(command[1:],['--serve']);self.assertNotIn('fixture-secret',' '.join(command))
            self.assertEqual(env['INKLEBERRY_SERVE_TOOLS'],'1')
            self.assertEqual(env['INKLEBERRY_SERVE_CONTEXT_TOKENS'],'65536')
            self.assertNotIn('INKLEBERRY_API_KEY',env)
            key=Path(env['INKLEBERRY_API_KEY_FILE'])
            self.assertEqual(key.read_text().strip(),'fixture-secret')
            if os.name=='posix':self.assertEqual(key.stat().st_mode&0o777,0o600)
            self.assertEqual((output/'bundle/lib/libinkleberry_backend.so.1').read_bytes(),provider.read_bytes())

    def test_launch_failure_cleans_only_its_own_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);server=root/'server';server.write_bytes(b'fixture-executable')
            provider=root/'provider';provider.write_bytes(b'fixture-provider')
            output=root/'receipt';output.mkdir()
            args=SimpleNamespace(output=output,server=server,provider=provider,model=root,profile='ar')
            with patch('qualify_long_tools.socket.socket',side_effect=OSError('injected bind setup')):
                with self.assertRaises(OSError):server_launch(args,'fixture-secret')
            self.assertFalse((output/'api-key').exists())
            # Use a fresh output bundle, but an existing key owned by someone else.
            args.output=root/'other';args.output.mkdir()
            existing=args.output/'api-key';existing.write_text('existing-credential')
            with self.assertRaises(FileExistsError):server_launch(args,'must-not-replace')
            self.assertEqual(existing.read_text(),'existing-credential')

    def test_profile_selection_and_mtp_identity_are_explicit(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ['server','provider','counter','tokenizer.json','model-00001-of-00001.safetensors','mtp.safetensors']:
                (root/name).write_bytes(name.encode())
            args=SimpleNamespace(server=root/'server',provider=root/'provider',counter=root/'counter',model=root,profile='ar')
            with patch.dict(os.environ,{},clear=True):
                self.assertNotIn(str(root/'mtp.safetensors'),artifact_identities(args))
                for profile in ['fixed','adaptive']:
                    args.profile=profile
                    with self.assertRaises(ValueError):artifact_identities(args)
            expected=hashlib.sha256((root/'mtp.safetensors').read_bytes()).hexdigest()
            for profile in ['fixed','adaptive']:
                args.profile=profile;args.output=root/profile;args.output.mkdir()
                with patch.dict(os.environ,{'INKLEBERRY_MTP_SHA256':expected}):
                    identities=artifact_identities(args);command,env=server_launch(args,'fixture-key')
                self.assertEqual(identities[str(root/'mtp.safetensors')],expected)
                self.assertEqual(env['INKLEBERRY_SERVE_PROFILE'],profile)
                self.assertEqual(env['INKLEBERRY_MTP_SHA256'],expected)
                self.assertEqual(command[1:],['--serve'])
                with patch.dict(os.environ,{'INKLEBERRY_MTP_SHA256':'0'*64}):
                    with self.assertRaises(ValueError):artifact_identities(args)
            (root/'mtp.safetensors').unlink()
            with self.assertRaises(FileNotFoundError):artifact_identities(args)

    def test_temporary_key_removed_on_startup_and_manifest_failure(self):
        for failure in ('spawn','manifest','existing-key'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);output=root/'receipt';output.mkdir()
                server=root/'server';server.write_bytes(b'fixture-executable')
                provider=root/'provider';provider.write_bytes(b'fixture-provider')
                args=SimpleNamespace(output=output,server=server,provider=provider,counter=root/'counter',
                    model=root,profile='ar',gpu='GPU-fixture',source_revision='a'*40,
                    source_manifest=None,targets=[8192])
                if failure=='manifest':(output/'manifest.json').mkdir()
                if failure=='existing-key':(output/'api-key').write_text('existing-credential')
                with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':args.gpu}), \
                        patch('qualify_long_tools.verify',return_value={}), \
                        patch('qualify_long_tools.artifact_identities',return_value={}), \
                        patch('qualify_long_tools.subprocess.Popen',side_effect=OSError('injected spawn failure')):
                    with self.assertRaises(OSError):campaign(args)
                if failure=='existing-key':self.assertEqual((output/'api-key').read_text(),'existing-credential')
                else:self.assertFalse((output/'api-key').exists())
                self.assertFalse(json.loads((output/'summary.json').read_text())['passed'])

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
