"""Compile the adapter using an installed-header fixture and public ABI mock only."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import jobs

ROOT=Path(__file__).resolve().parents[2]


class Client(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.prefix=cls.root/'sdk';(cls.prefix/'include').mkdir(parents=True);(cls.prefix/'lib').mkdir()
        for name in ('ifn_core.h','ifn_version.h','ifn_infer.h','ifn_infer_inkling.h'):
            shutil.copyfile(ROOT/'include'/name,cls.prefix/'include'/name)
        subprocess.run(['cc','-std=c11','-I'+str(cls.prefix/'include'),'-c',str(ROOT/'eval/tests/mock_provider.c'),'-o',str(cls.root/'mock.o')],check=True,capture_output=True)
        subprocess.run(['ar','rcs',str(cls.prefix/'lib/libinkleberry_backend.a'),str(cls.root/'mock.o')],check=True,capture_output=True)
        cls.build=cls.root/'build'
        subprocess.run(['make','-C',str(ROOT/'eval'),'PREFIX='+str(cls.prefix),'BUILD='+str(cls.build)],check=True,capture_output=True)
        cls.client=cls.build/'client'

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def call(self,data,mode=''):
        path=self.root/'jobs';path.write_bytes(data)
        return subprocess.run([str(self.client),'mock-model-not-real',str(path)],capture_output=True,
                              env=dict(os.environ,INKLEBERRY_EVAL_MOCK_MODE=mode),timeout=10)

    def test_valid_public_abi_consumer(self):
        result=self.call(b'assessment-one\n4\ntest\n')
        self.assertEqual(result.returncode,0,result.stderr)
        rows=[json.loads(x) for x in result.stdout.splitlines()]
        self.assertEqual(rows[-1],dict(kind='end',execution_ok=True,cases=1,status=0))
        self.assertEqual(rows[2]['content'],'42')
        self.assertEqual(rows[0]['backend'],'artalis.inkleberry')

    def test_ordinary_errors_wrong_profile_and_cleanup_fail_closed(self):
        for mode in ('error','result_error','profile','close'):
            r=self.call(b'assessment-one\n4\ntest\n',mode)
            self.assertNotEqual(r.returncode,0,mode)
            self.assertFalse(json.loads(r.stdout.splitlines()[-1])['execution_ok'])

    def test_malformed_input_never_passes(self):
        for data in (b'',b'bad id\n4\ntest\n',b'a\n-1\nx\n',b'a\n9999999999\nx\n',b'a\n4\nx',b'a\n4\nt\0st\n'):
            self.assertNotEqual(self.call(data).returncode,0,data)

    def test_budget_disposition_preserved_for_scorer(self):
        r=self.call(b'assessment-one\n4\ntest\n','budget')
        self.assertEqual(r.returncode,0)
        row=json.loads(r.stdout.splitlines()[2]);self.assertEqual(row['finish'],2)

    def test_boundary_not_linked_to_engine_source(self):
        source=(ROOT/'eval/client.c').read_text()
        self.assertNotIn('engine_internal',source);self.assertNotIn('cuda_abi',source)
        self.assertNotIn('src/',source)
        make=(ROOT/'eval/Makefile').read_text()
        self.assertNotIn('-Isrc',make);self.assertIn('$(PREFIX)/include',make)
        package=json.loads((ROOT/'config/package.json').read_text())
        self.assertFalse(any(p.startswith('eval/') for p in package['source_files']))

    def test_make_rebuilds_for_sdk_flags_headers_and_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); sdk=root/'sdk'; shutil.copytree(self.prefix,sdk)
            def build(prefix=sdk, flags='-O2'):
                p=subprocess.run(['make','-C',str(ROOT/'eval'),'PREFIX='+str(prefix),
                                  'BUILD='+str(root/'build'),'CFLAGS='+flags],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr)
                return '-std=c11' in p.stdout
            self.assertTrue(build()); self.assertTrue(build())
            self.assertTrue(build(flags='-O0')); self.assertTrue(build(flags='-O0'))
            for path in (sdk/'include/ifn_infer.h',sdk/'lib/libinkleberry_backend.a'):
                time.sleep(0.02); path.touch()
                self.assertTrue(build(flags='-O0'),str(path)); self.assertTrue(build(flags='-O0'))
            other=root/'other-sdk'; shutil.copytree(sdk,other)
            self.assertTrue(build(prefix=other,flags='-O0'))
            p=subprocess.run(['make','-C',str(ROOT/'eval'),'PREFIX='+str(root/'missing'),
                              'BUILD='+str(root/'build')],capture_output=True)
            self.assertNotEqual(p.returncode,0)


if __name__=='__main__':unittest.main()
