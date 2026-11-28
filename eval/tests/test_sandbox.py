"""Owned-container cleanup and output/deadline bounds without Docker access."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sandbox


class Sandbox(unittest.TestCase):
    def test_output_cap_and_deadline(self):
        with self.assertRaisesRegex(ValueError,'output limit'):
            sandbox.bounded([sys.executable,'-c','import sys;sys.stdout.write("x"*2000000)'],timeout=5)
        with self.assertRaisesRegex(ValueError,'timeout'):
            sandbox.bounded([sys.executable,'-c','import time;time.sleep(10)'],timeout=0.1)

    def test_no_host_fallback_or_mutable_image(self):
        task=dict(language='python',inputs=[[1]])
        with self.assertRaises(ValueError):sandbox.run_code('def solve(a):return 1',task,'python:latest')

    def test_owned_container_removed_on_timeout(self):
        cid='a'*64;calls=[]
        def docker(args,**kwargs):
            calls.append(args)
            if args[1]=='create':
                mount=args[args.index('--mount')+1]
                work=Path(mount.split('src=')[1].split(',dst=')[0])
                self.assertEqual(json.loads((work/'inputs.json').read_text()),[[1]])
                self.assertFalse(any('expected' in p.name for p in work.iterdir()))
                return subprocess.CompletedProcess(args,0,stdout=cid+'\n')
            return subprocess.CompletedProcess(args,0,stdout='')
        with patch('sandbox.subprocess.run',side_effect=docker),patch('sandbox.bounded',side_effect=ValueError('timeout')):
            with self.assertRaises(ValueError):sandbox.run_code('def solve(a):return 1',dict(language='python',inputs=[[1]]),'sha256:'+'0'*64)
        self.assertEqual(calls[-1],['docker','rm','-f',cid])
        args=calls[0]
        for value in ('none','--read-only','--cap-drop','no-new-privileges','65534:65534','--pids-limit','--memory'):
            self.assertIn(value,args)
        self.assertNotIn('--privileged',args);self.assertNotIn('--gpus',args)


if __name__=='__main__':unittest.main()
