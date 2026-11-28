"""Installed-public-header transport fixture; no engine sources or GPU model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from client import Client
from run import normal, matches


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name)
        sdk=cls.root/'sdk'; (sdk/'include').mkdir(parents=True)
        for name in ('ifn_core.h','ifn_version.h','ifn_infer.h','ifn_infer_inkling.h'):
            shutil.copyfile(HERE.parents[1]/'include'/name,sdk/'include'/name)
        cls.worker=cls.root/'worker'
        subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Wpedantic','-Werror',
                        '-I'+str(sdk/'include'),str(HERE/'worker.c'),str(HERE/'tests/fixture.c'),
                        '-o',str(cls.worker)],check=True,capture_output=True)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_token_transport_cancellation_and_recovery(self):
        with tempfile.TemporaryFile() as err:
            c=Client(self.worker,'mock-not-model',err)
            try:
                self.assertEqual(c.decode(c.encode('hello')),'hello')
                for cancel,finish,count in [(-1,5,0),(1,5,1),(0,1,6)]:
                    row=c.generate([1,2,3],b'host-scope',cancel)
                    self.assertEqual(row['finish'],finish); self.assertEqual(len(row['tokens']),count)
                c.close()
            finally:
                if not c.closed:c.abort()

    def test_invalid_wire_and_native_failure_are_not_success(self):
        for data,mode in [(b'G 999999 0 0\n',''),(b'E 2 1\nx\n',''),(b'G 1 0 0\n999999\n\n',''),
                          (b'G 1 0 0\n1\n\n','error'),(b'Q\n','close')]:
            p=subprocess.run([str(self.worker),'mock-not-model'],input=data,capture_output=True,timeout=5,
                             env=dict(os.environ,IFN_TOOL_FIXTURE_MODE=mode))
            self.assertNotEqual(p.returncode,0,(data,mode))
            self.assertFalse(json.loads(p.stdout.splitlines()[-1])['closed'])

    def test_abort_reaps_owned_worker(self):
        with tempfile.TemporaryFile() as err:
            c=Client(self.worker,'mock-not-model',err)
            c.abort()
            self.assertIsNotNone(c.process.poll())

    def test_receipt_errors_and_stale_metadata_never_count_as_success(self):
        good=dict(status=0,run_status=0,finish=1,generated_tokens=1,reused_tokens=0,tokens=[200006])
        normal(good)
        for patch in ({'status':False},{'run_status':9},{'finish':2},{'generated_tokens':2},
                      {'tokens':[True]},{'reused_tokens':-1}):
            with self.assertRaises(RuntimeError):normal(dict(good,**patch))
        self.assertTrue(matches('42',42))
        self.assertFalse(matches('42.0',42))
        self.assertFalse(matches('{"n":true}',{'n':1}))
        self.assertFalse(matches('{"n":1,"n":1}',{'n':1}))
