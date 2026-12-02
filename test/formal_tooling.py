#!/usr/bin/env python3
"""Exercise formal-runner CLI paths and real mutant compiler flag forwarding."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CC, FLAGS = ['cc'], []


class FormalTooling(unittest.TestCase):
    def test_output_defaults_overrides_and_freshness(self):
        for path in sorted((ROOT/'tools/formal').glob('*.py')):
            with self.subTest(runner=path.name), tempfile.TemporaryDirectory() as folder:
                folder=Path(folder).resolve()
                name={'cancellation':'cancel','notification':'notify','http_flow':'http-flow'}.get(path.stem,path.stem)
                driver=folder/'.build'/('formal-'+name)
                driver.parent.mkdir();driver.write_bytes(b'preserve driver')
                spec=importlib.util.spec_from_file_location('checked_'+path.stem,path)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                selected=[]

                def prove(args, *unused):
                    output=Path(args.output).resolve()
                    output.mkdir(parents=True,exist_ok=False)
                    selected.append(output)

                def invoke(*args):
                    with patch.object(sys,'argv',[str(path),'--driver',str(driver),'--proofs',*args]):
                        module.main()

                old=Path.cwd()
                try:
                    os.chdir(folder)
                    environment=dict(os.environ);environment.pop('IFN_FORMAL_OUTPUT',None)
                    with patch.dict(os.environ,environment,clear=True), patch.object(module,'generated',return_value={}), patch.object(module,'proofs',side_effect=prove):
                        invoke()
                        self.assertNotEqual(selected[-1],driver)
                        self.assertEqual(driver.read_bytes(),b'preserve driver')
                        with self.assertRaises(FileExistsError): invoke()
                        os.environ['IFN_FORMAL_OUTPUT']='environment-proof'
                        invoke();self.assertEqual(selected[-1],folder/'environment-proof')
                        invoke('--output','explicit-proof')
                        self.assertEqual(selected[-1],folder/'explicit-proof')
                finally:
                    os.chdir(old)

    def test_make_forwards_compile_and_link_flags(self):
        result=subprocess.run(['make','-n','formal-retirement-data-check','formal-notify-data-check',
                               'CC=checked-compiler','CFLAGS=-DIFN_FORWARD_COMPILE=1',
                               'LDFLAGS=-fsanitize=undefined'],cwd=ROOT,capture_output=True,text=True,check=True)
        for name in ['retirement','notification']:
            lines=[s for s in result.stdout.splitlines() if 'test/formal_'+name+'.py --cc ' in s]
            self.assertEqual(len(lines),1)
            argv=shlex.split(lines[0]);self.assertEqual(argv[argv.index('--cc')+1],'checked-compiler')
            flags=shlex.split(argv[argv.index('--flags')+1])
            self.assertEqual(flags,['-DIFN_FORWARD_COMPILE=1','-fsanitize=undefined'])

    def test_real_mutant_compilers_receive_flags(self):
        for name,method in [('retirement','Retirement'),('notification','Notification')]:
            with self.subTest(suite=name), tempfile.TemporaryDirectory(prefix='ifn flags ') as folder:
                folder=Path(folder).resolve();wrapper=folder/'checked compiler.py';log=folder/'commands.jsonl'
                extra=['-DIFN_FORMAL_FORWARD=1','-DIFN_FORMAL_QUOTED="two words"']
                expected=FLAGS+extra
                wrapper.write_text('import json,sys,subprocess\n'
                    +'expected='+repr(expected)+'\n'
                    +'if any(x not in sys.argv[1:] for x in expected):\n'
                    +'    sys.exit("missing forwarded compiler flags")\n'
                    +'with open('+repr(str(log))+',"a") as out: out.write(json.dumps(sys.argv[1:])+"\\n")\n'
                    +'sys.exit(subprocess.call('+repr(CC)+'+sys.argv[1:]))\n')
                compiler=shlex.join([sys.executable,str(wrapper)])
                command=[sys.executable,str(ROOT/'test'/('formal_'+name+'.py')),'--cc',compiler,
                         '--flags='+shlex.join(expected),method+'.test_actual_c_guards_and_named_mutations']
                result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                commands=[json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(len(commands),3)  # real baseline plus both named C mutants
                self.assertTrue(all(all(flag in argv for flag in expected) for argv in commands))
                # The plumbing guard must reject a deliberately omitted flag argument.
                bad=[value for value in command if not value.startswith('--flags=')]
                result=subprocess.run(bad,cwd=ROOT,capture_output=True,text=True,timeout=180)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('missing forwarded compiler flags',result.stdout+result.stderr)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    args=parser.parse_args()
    CC,FLAGS=shlex.split(args.cc),shlex.split(args.flags)
    unittest.main(argv=['formal_tooling'])
