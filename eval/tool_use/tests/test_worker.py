"""Installed-public-header transport fixture; no engine sources or GPU model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import signal
import time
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
        (sdk/'lib').mkdir()
        cls.sdk=sdk
        for name in ('ifn_core.h','ifn_version.h','ifn_infer.h','ifn_infer_inkling.h'):
            shutil.copyfile(HERE.parents[1]/'include'/name,sdk/'include'/name)
        cls.worker=cls.root/'worker'
        subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Wpedantic','-Werror',
                        '-I'+str(sdk/'include'),str(HERE/'worker.c'),str(HERE/'tests/fixture.c'),
                        '-o',str(cls.worker)],check=True,capture_output=True)
        subprocess.run(['cc','-O2','-std=c11','-I'+str(sdk/'include'),'-c',
                        str(HERE/'tests/fixture.c'),'-o',str(cls.root/'fixture.o')],check=True,capture_output=True)
        subprocess.run(['ar','rcs',str(sdk/'lib/libinkleberry.a'),str(cls.root/'fixture.o')],check=True,capture_output=True)
        # Archive tools on macOS reject a zero-member archive. The mock's
        # symbols are resolved from the first archive, so this member stays idle.
        subprocess.run(['ar','rcs',str(sdk/'lib/libinkleberry_backend.a'),str(cls.root/'fixture.o')],check=True,capture_output=True)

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

    def test_overflow_and_malformed_numbers_never_reach_inference(self):
        frames = [b'G 1 0 0\n'+token+b'\n\n' for token in
                  (b'4294967297', b'18446744073709551617', b'-1', b'+1', b'200058', b'1junk', b'9'*200)]
        frames += [b'E 4294967296 0\n\n', b'D 4294967297\n1\n', b'G 1 4294967296 0\n1\n\n',
                   b'G 1 0 4294967296\n1\n\n', b'G 1 0 0 junk\n1\n\n']
        for data in frames:
            p=subprocess.run([str(self.worker),'mock-not-model'],input=data,capture_output=True,timeout=5)
            self.assertNotEqual(p.returncode,0,data)
            rows=[json.loads(line) for line in p.stdout.splitlines()]
            self.assertFalse(any('generated_tokens' in row for row in rows),data)

    def test_worker_stays_in_supervisors_group_and_pipe_deadlines_apply(self):
        for frame in (b'E 0 1\nx\n', b'x'*(2*1024*1024)):
            with tempfile.TemporaryFile() as err:
                c=Client(self.worker,'mock-not-model',err)
                try:
                    self.assertEqual(os.getpgid(c.process.pid),os.getpgrp())
                    os.kill(c.process.pid,signal.SIGSTOP)
                    start=time.monotonic()
                    with self.assertRaises(TimeoutError):c.call(frame,timeout=0.15)
                    self.assertLess(time.monotonic()-start,3)
                finally:
                    os.kill(c.process.pid,signal.SIGCONT)
                    c.abort()

    def test_outer_timeout_cannot_leave_worker_running(self):
        sys.path.insert(0,str(HERE.parents[1]/'tools'))
        from process_tree import run as owned_run
        pid_file=self.root/'timeout-worker.pid'
        code=(f'import sys,time,pathlib;sys.path.insert(0,{str(HERE)!r});from client import Client;'
              f'c=Client({str(self.worker)!r},"fixture",sys.stderr);'
              f'pathlib.Path({str(pid_file)!r}).write_text(str(c.process.pid));time.sleep(60)')
        pid=None
        try:
            with self.assertRaises(subprocess.TimeoutExpired):owned_run([sys.executable,'-c',code],timeout=1)
            pid=int(pid_file.read_text())
            # A killed orphan may briefly remain a zombie awaiting init/reaping;
            # it must never remain a running/stopped worker holding resources.
            stat=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
            self.assertTrue(not stat or stat.startswith('Z'),stat)
        finally:
            if pid:
                try:os.kill(pid,signal.SIGKILL)
                except ProcessLookupError:pass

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

    def test_make_tracks_sdk_flags_headers_and_both_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); sdk=root/'sdk'; shutil.copytree(self.sdk,sdk)
            def build(prefix=sdk, flags='-O2'):
                p=subprocess.run(['make','-C',str(HERE),'PREFIX='+str(prefix),
                                  'BUILD='+str(root/'build'),'CFLAGS='+flags],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr)
                return '-std=c11' in p.stdout
            self.assertTrue(build()); self.assertTrue(build())
            self.assertTrue(build(flags='-O0')); self.assertTrue(build(flags='-O0'))
            for path in (sdk/'include/ifn_infer.h',sdk/'lib/libinkleberry.a',sdk/'lib/libinkleberry_backend.a'):
                time.sleep(0.02); path.touch()
                self.assertTrue(build(flags='-O0'),str(path))
                self.assertTrue(build(flags='-O0'))
            other=root/'other-sdk'; shutil.copytree(sdk,other)
            self.assertTrue(build(prefix=other,flags='-O0'))
            p=subprocess.run(['make','-C',str(HERE),'PREFIX='+str(root/'missing'),
                              'BUILD='+str(root/'build')],capture_output=True)
            self.assertNotEqual(p.returncode,0)
