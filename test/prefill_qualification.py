#!/usr/bin/env python3
"""Reject superficial cancellation claims and incomplete recovery histories."""
import copy
from pathlib import Path
import sys
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_prefill import main, validate


def fixture():
    result=[]
    for profile in range(3):
        result.append(dict(kind='baseline',profile=profile,output=[42,200006]))
        for repetition in range(3):
            result.extend([dict(kind='prefill',profile=profile,repetition=repetition,passed=True,
                observed=2048,processed=4096,input_tokens=32768,generated=0,cancel_ns=300000000),
                dict(kind='recovery',profile=profile,repetition=repetition,passed=True,output=[42,200006])])
    return result+[dict(kind='end',passed=True)]


class PrefillProof(unittest.TestCase):
    def test_supervisor_separates_guard_diagnostics_and_verifies_source(self):
        for changed in [False,True]:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                executable=root/'client';executable.write_bytes(b'client')
                provider=root/'provider';provider.write_bytes(b'provider')
                for name in ['tokenizer.json','model-00001-of-00001.safetensors','mtp.safetensors']:
                    (root/name).write_bytes(b'fixture-not-executed')
                output=root/'receipt'
                argv=['qualify_prefill','--executable',str(executable),'--provider',str(provider),
                      '--model',str(root),'--output',str(output),'--gpu','GPU-not-executed',
                      '--library-path',str(root),'--source-revision','0'*40]
                def fake_run(command,**kwargs):
                    self.assertEqual(kwargs['env']['INKLEBERRY_TEST_GUARD_STDERR'],'1')
                    for record in fixture():kwargs['stdout'].write(json.dumps(record)+'\n')
                    return SimpleNamespace(returncode=0)
                with patch.object(sys,'argv',argv),patch('qualify_prefill.sys.platform','linux'),patch('qualify_prefill.run',side_effect=fake_run),patch('qualify_prefill.verify',side_effect=[{'source':'a'},{'source':'b' if changed else 'a'}]):
                    if changed:
                        with self.assertRaises(ValueError):main()
                    else:main()
                self.assertEqual(json.loads((output/'summary.json').read_text())['passed'],not changed)

    def test_complete_matrix(self):self.assertEqual(len(validate(fixture())['cases']),9)
    def test_reject_incomplete_or_duplicate_history(self):
        for history in [fixture()[:-1],fixture()+[dict(kind='end',passed=True)],fixture()[1:]]:
            with self.assertRaises((ValueError,IndexError)):validate(history)
    def test_reject_preentry_full_prompt_decode_and_slow_cancel(self):
        for key,value in [('observed',0),('processed',32768),('generated',1),('cancel_ns',5000000000),('passed',False),('processed',1),('observed',True)]:
            history=fixture();history[1][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(history)
    def test_recovery_tokens_must_match_profile_baseline(self):
        history=fixture();history[2]['output']=[43,200006]
        with self.assertRaises(ValueError):validate(history)
    def test_reject_reordered_profile_or_repetition(self):
        for index,key,value in [(1,'profile',2),(2,'repetition',2),(7,'profile',0)]:
            history=copy.deepcopy(fixture());history[index][key]=value
            with self.assertRaises(ValueError):validate(history)


if __name__=='__main__':unittest.main()
