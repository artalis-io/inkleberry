#!/usr/bin/env python3
"""Independent acceptance-oracle tests; CPU checks do not qualify model quality."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_context import calibrated, listening_port, main, prompt, validate_response


class ContextAcceptance(unittest.TestCase):
    def collected(self, text='cobalt-river-4371', finish='stop', tokens=512):
        return [json.dumps(dict(choices=[dict(message=dict(content=text),finish_reason=finish)],
                                usage=dict(prompt_tokens=tokens,completion_tokens=8)))]

    def stream(self):
        return [json.dumps(dict(choices=[dict(delta=dict(content='cobalt-river-4371'),finish_reason=None)])),
                json.dumps(dict(choices=[dict(delta={},finish_reason='stop')])),
                json.dumps(dict(choices=[],usage=dict(prompt_tokens=512,completion_tokens=8))), '[DONE]']

    def check(self, frames, streaming=False, status=200):
        return validate_response(status,{'x-request-id':'req-test-1'},frames,streaming,512,'cobalt-river-4371')

    def test_guard_failure_leaves_failed_receipt_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            artifact=root/'artifact';artifact.write_text('fixture-not-executed')
            output=root/'receipt'
            argv=['qualify_context','--server',str(artifact),'--provider',str(artifact),
                  '--counter',str(artifact),'--model',str(root),'--output',str(output),
                  '--source-revision','0'*40,'--gpu','GPU-not-executed']
            with patch.object(sys,'argv',argv),patch('qualify_context.run',return_value=SimpleNamespace(returncode=3)) as run:
                with self.assertRaises(SystemExit) as error:main()
                self.assertEqual(error.exception.code,3);self.assertEqual(run.call_count,1)
            self.assertFalse(json.loads((output/'summary.json').read_text())['passed'])
            with patch.object(sys,'argv',argv),patch('qualify_context.run') as run:
                with self.assertRaises(FileExistsError):main()
                run.assert_not_called()

    def test_native_listen_notification_is_json_not_fixture_text(self):
        self.assertEqual(listening_port('{"port": 12345}'),12345)
        for line in ['12345','{"port":true}','{"port":0}','{"port":65536}','{"port":"12345"}']:
            with self.subTest(line=line),self.assertRaises((ValueError,KeyError,TypeError)):
                listening_port(line)

    def test_positive_collected_and_streaming(self):
        self.assertEqual(self.check(self.collected())['prompt_tokens'],512)
        self.assertEqual(self.check(self.stream(),True)['completion_tokens'],8)

    def test_wrong_answer_token_count_and_incomplete_output_fail(self):
        for frames in [self.collected('wrong'),self.collected(finish='length'),self.collected(tokens=511),
                       [json.dumps({'error':{'code':'unavailable'}})]]:
            with self.subTest(frames=frames), self.assertRaises((ValueError,KeyError)):
                self.check(frames)
        with self.assertRaises(ValueError):self.check(self.collected(),status=503)
        with self.assertRaises(ValueError):
            validate_response(200,{},self.collected(),False,512,'cobalt-river-4371')

    def test_stream_requires_complete_unique_terminal_usage_and_no_error(self):
        good=self.stream()
        cases=[good[:-1],good+['[DONE]'],good[:-1]+[good[-2],'[DONE]'],
               [json.dumps({'error':{'code':'incomplete_generation'}}),'[DONE]'],
               [good[0],good[-1]]]
        for frames in cases:
            with self.subTest(frames=frames), self.assertRaises((ValueError,KeyError)):
                self.check(frames,True)

    def test_needle_occurs_once_and_moves_in_real_content(self):
        for position in [.1,.5,.9]:
            value=prompt(100,position,'unique-secret')
            self.assertEqual(value.count('RECORD_TARGET=unique-secret'),1)
            self.assertEqual(value.count('ordinary filler record.\n'),100)
            self.assertIn('without quotes',value)

    def test_calibration_uses_final_prompt_counts_and_is_bounded(self):
        with patch('qualify_context.count',side_effect=[600,512]) as count:
            text,actual=calibrated(None,512,.5,'secret')
            self.assertEqual(actual,512);self.assertEqual(count.call_count,2)
            self.assertEqual(count.call_args.args[1],text)
        with patch('qualify_context.count',return_value=10000) as count:
            with self.assertRaises(ValueError):calibrated(None,512,.5,'secret')
            self.assertEqual(count.call_count,8)


if __name__=='__main__':unittest.main()
