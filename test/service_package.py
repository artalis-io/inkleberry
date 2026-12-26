#!/usr/bin/env python3
"""Real native configuration, credential and notification boundaries; no CUDA."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import http.client
import signal
import time
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import release
from cuda_profile import profile

OPTIONS=Path(sys.argv.pop(1)).resolve()
SERVER=Path(sys.argv.pop(1)).resolve()
PROVIDER=Path(sys.argv.pop(1)).resolve()


class Service(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.model=self.root/'external-model';self.model.mkdir()
        for name in ['tokenizer.json','model-00001-of-00001.safetensors','mtp.safetensors']:
            (self.model/name).write_text('fixture')
        subprocess.run([sys.executable,str(ROOT/'test/chat_fixtures.py'),str(self.model/'tokenizer.json')],check=True)
        self.key=self.root/'secret';self.key.write_text('fixture-secret\n');self.key.chmod(0o600)
        self.env={k:v for k,v in os.environ.items() if not k.startswith(('INKLEBERRY_', 'WATCHDOG_','NOTIFY_SOCKET','CREDENTIALS_DIRECTORY'))}
        self.env.update(INKLEBERRY_SERVE_MODEL=str(self.model),
            INKLEBERRY_TOKENIZER_SHA256=hashlib.sha256((self.model/'tokenizer.json').read_bytes()).hexdigest(),INKLEBERRY_WEIGHTS_SHA256='1'*64,
            INKLEBERRY_API_KEY_FILE=str(self.key),CUDA_VISIBLE_DEVICES='GPU-00000000-0000-0000-0000-000000000000')

    def tearDown(self):self.tmp.cleanup()

    def check(self,**values):
        return subprocess.run([str(OPTIONS),str(PROVIDER)],env=dict(self.env,**values),capture_output=True,text=True)

    def test_profile_discovery(self):
        expected = {
            "ar": "inkling-mini grouped-mma-v1 - 0 0",
            "fixed": "inkling-mini - nvfp4-mtp 4 0",
            "adaptive": "inkling-mini - nvfp4-mtp 7 1",
            "mtp1": "inkling-mini grouped-mma-mtp1-v1 nvfp4-mtp 0 0",
            "small-vision": "inkling-small - - 0 0",
            "small": "inkling-small small-bf16-nvfp4x4-review-v1 - 0 0",
        }
        for name, description in expected.items():
            with self.subTest(name=name):
                self.assertEqual(subprocess.check_output(
                    [OPTIONS, PROVIDER, name], text=True).strip(), description)
        for name in ("", "AR", "small-extra", "unknown"):
            with self.subTest(name=name):
                self.assertEqual(self.check(INKLEBERRY_SERVE_PROFILE=name).returncode, 2)
                result = subprocess.run([SERVER, self.model, PROVIDER, "0", name],
                                        env=self.env, capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 2)

    def test_latency_drafts_require_mtp_artifact(self):
        for name in ("fixed", "adaptive"):
            with self.subTest(name=name):
                config = dict(INKLEBERRY_SERVE_PROFILE=name)
                self.assertEqual(self.check(**config).returncode, 2)
                config["INKLEBERRY_MTP_SHA256"] = "2" * 64
                self.assertEqual(self.check(**config).returncode, 0)
                self.assertEqual(self.check(**config, INKLEBERRY_SERVE_POLICY="throughput").returncode, 2)
        (self.model / "mtp.safetensors").unlink()
        self.assertEqual(self.check().returncode, 0)
        self.assertEqual(self.check(**config).returncode, 2)

    def test_shipped_environment_example_is_accepted(self):
        values={}
        for line in (ROOT/'deploy/service.env.example').read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):continue
            name,value=line.split('=',1)
            values[name]=value
        # Replace only deployment-specific placeholders with external fixtures.
        for name in ('CUDA_VISIBLE_DEVICES','INKLEBERRY_SERVE_MODEL',
                     'INKLEBERRY_TOKENIZER_SHA256','INKLEBERRY_WEIGHTS_SHA256'):
            self.assertIn(name,values)
            values[name]=self.env[name]
        for policy,extra,expected in [('latency',{},(0,0,0)),
                ('throughput',{},(1,0,0)),
                ('throughput',{'INKLEBERRY_SERVE_REFILL':'1'},(1,1,1))]:
            with self.subTest(policy=policy,extra=extra):
                result=self.check(**dict(values,INKLEBERRY_SERVE_POLICY=policy,**extra))
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertEqual(tuple(map(int,result.stdout.split()[-3:])),expected)

    def test_prefix_cache_requires_explicit_budget_and_credentials(self):
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_PREFIX_CACHE='yes').returncode,0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_PREFIX_CACHE='1').returncode,0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB='0').returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB='2048').returncode,0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB='1048577').returncode,0)

    def test_prefill_default_follows_refill_with_explicit_override(self):
        cases=[({},(0,0,0)),
               (dict(INKLEBERRY_SERVE_POLICY='throughput'),(1,0,0)),
               (dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='0'),(1,0,0)),
               (dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1'),(1,1,1)),
               (dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1',INKLEBERRY_SERVE_PREFILL_SLICES='1'),(1,1,1)),
               (dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1',INKLEBERRY_SERVE_PREFILL_SLICES='0'),(1,1,0)),
               (dict(INKLEBERRY_SERVE_PREFILL_SLICES='0'),(0,0,0))]
        for env,expected in cases:
            with self.subTest(env=env):
                result=self.check(**env)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertEqual(tuple(map(int,result.stdout.split()[-3:])),expected)

    def test_singleton_vision_cli(self):
        self.assertEqual(self.check(INKLEBERRY_SERVE_PROFILE="small-vision").returncode, 2)
        env = dict(self.env, INKLEBERRY_API_KEY="fixture-key")
        env.pop("INKLEBERRY_API_KEY_FILE")
        def run(**extra):
            return subprocess.run([SERVER, self.model, self.root / "missing.so", "0", "small-vision"],
                                  env={**env, **extra}, capture_output=True, timeout=5)

        for extra in ({}, dict(INKLEBERRY_SERVE_VISION_CELLS="1",
                               INKLEBERRY_SERVE_CONTEXT_TOKENS="8704")):
            result = run(**extra)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"Cannot load provider library", result.stderr)
        for key, value in (("POLICY", "throughput"), ("REFILL", "1"), ("PREFILL_SLICES", "1"),
                           ("VISION", "0"), ("VISION_CELLS", "0"), ("VISION_CELLS", "513"),
                           ("VISION_HISTORY", "compare"), ("VISION_HISTORY", "latest"),
                           ("CONTEXT_TOKENS", "8705"), ("TOOLS", "1"), ("PREFIX_CACHE", "1")):
            with self.subTest(key=key, value=value):
                self.assertEqual(run(**{"INKLEBERRY_SERVE_" + key: value}).returncode, 2)
        del env["INKLEBERRY_API_KEY"]
        self.assertEqual(run().returncode, 2)

    def test_small_requires_explicit_development_host(self):
        config=dict(INKLEBERRY_SERVE_POLICY="throughput", INKLEBERRY_SERVE_REFILL="1",
                    INKLEBERRY_SERVE_PREFILL_SLICES="0")
        self.assertNotEqual(self.check(**config, INKLEBERRY_SERVE_PROFILE="small").returncode, 0)
        gateway = dict(INKLEBERRY_SERVE_MODE="gateway-managed",
                       INKLEBERRY_SERVE_BIND_ADDRESS="127.0.0.1")
        for extra in (dict(INKLEBERRY_SERVE_BIND_ADDRESS="0.0.0.0"),
                      dict(INKLEBERRY_SERVE_BIND_ADDRESS=""),
                      dict(INKLEBERRY_SERVE_BIND_ADDRESS="192.0.2.1"),
                      dict(INKLEBERRY_API_KEY="fixture-key"),
                      dict(INKLEBERRY_SERVE_MODE="typo")):
            with self.subTest(extra=extra):
                env = {**self.env, **config, **gateway, **extra}
                env.pop("INKLEBERRY_API_KEY_FILE", None)
                result = subprocess.run([SERVER,self.model,PROVIDER,"0","small"],
                                        env=env,capture_output=True,timeout=5)
                self.assertEqual(result.returncode, 2)
        config["INKLEBERRY_API_KEY"]="fixture-key"
        for extra in (dict(INKLEBERRY_API_KEY=""), dict(INKLEBERRY_SERVE_POLICY="latency"),
                      dict(INKLEBERRY_SERVE_REFILL="0"), dict(INKLEBERRY_SERVE_PREFILL_SLICES="1"),
                      dict(INKLEBERRY_SERVE_CONTEXT_TOKENS="8705"), dict(INKLEBERRY_WEIGHTS_SHA256="")):
            with self.subTest(extra=extra):
                result=subprocess.run([SERVER,self.model,PROVIDER,"0","small"],
                                      env={**self.env,**config,**extra},capture_output=True,timeout=5)
                self.assertEqual(result.returncode,2)

    def test_mtp1_is_explicit_fixed_throughput(self):
        config=dict(INKLEBERRY_SERVE_PROFILE='mtp1',INKLEBERRY_MTP_SHA256='2'*64,
                    INKLEBERRY_SERVE_POLICY='throughput')
        self.assertEqual(self.check(**config).returncode,0)
        self.assertEqual(self.check(**dict(config,INKLEBERRY_SERVE_REFILL='0',INKLEBERRY_SERVE_PREFILL_SLICES='0')).returncode,0)
        for extra in (dict(INKLEBERRY_SERVE_POLICY='latency'),
                      dict(INKLEBERRY_SERVE_REFILL='1'),
                      dict(INKLEBERRY_SERVE_PREFILL_SLICES='1'),
                      dict(INKLEBERRY_MTP_SHA256=''),
                      dict(INKLEBERRY_SERVE_PREFIX_CACHE='1')):
            with self.subTest(extra=extra):
                self.assertNotEqual(self.check(**dict(config,**extra)).returncode,0)

    def test_throughput_policy_is_explicit_and_compatible(self):
        self.assertEqual(self.check(INKLEBERRY_SERVE_POLICY='throughput').returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_POLICY='latency').returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1').returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1',INKLEBERRY_SERVE_PREFILL_SLICES='1').returncode,0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_PREFILL_SLICES='1').returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_PREFILL_SLICES='0').returncode,0)
        for value in ('2','yes',''):
            self.assertNotEqual(self.check(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_REFILL='1',INKLEBERRY_SERVE_PREFILL_SLICES=value).returncode,0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_REFILL='0').returncode,0)
        for value in ('1','2','yes','01','-1',''):
            self.assertNotEqual(self.check(INKLEBERRY_SERVE_REFILL=value).returncode,0)
        for values in [dict(INKLEBERRY_SERVE_POLICY='auto'),dict(INKLEBERRY_SERVE_COHORT_WAIT_MS='101'),
                       dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_PROFILE='fixed',INKLEBERRY_MTP_SHA256='2'*64),
                       dict(INKLEBERRY_SERVE_POLICY='throughput',INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB='2048')]:
            self.assertNotEqual(self.check(**values).returncode,0)

    def test_configuration_and_private_credential(self):
        result=self.check();self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.check(INKLEBERRY_SERVE_CONTEXT_TOKENS="32768").returncode,0)
        for name,value in [('INKLEBERRY_SERVE_TOOLS','yes'),('INKLEBERRY_SERVE_PORT','0'),('INKLEBERRY_SERVE_PORT','65536'),
            ('INKLEBERRY_SERVE_RETAINED','-1'),('INKLEBERRY_SERVE_QUEUE_MS','+50'),
            ('INKLEBERRY_SERVE_DEADLINE_MS','42949672960'),('INKLEBERRY_SERVE_QUEUED','100'),
            ('INKLEBERRY_SERVE_CONTEXT_TOKENS','63'),('INKLEBERRY_SERVE_CONTEXT_TOKENS','1048577'),
            ('INKLEBERRY_SERVE_CONTEXT_TOKENS','-1'),('INKLEBERRY_SERVE_CONTEXT_TOKENS','0'),
            ('INKLEBERRY_SERVE_PROFILE','unknown'),('INKLEBERRY_SERVE_PORRT','1234'),
            ('CUDA_VISIBLE_DEVICES','0'),('CUDA_VISIBLE_DEVICES',self.env['CUDA_VISIBLE_DEVICES']+',GPU-other'),
            ('INKLEBERRY_API_KEY','must-not-be-logged'),('INKLEBERRY_SERVE_MODEL',str(self.root/'absent')),
            ('INKLEBERRY_SERVE_BUILD_ID',''),('INKLEBERRY_SERVE_BUILD_ID','bad\nlabel'),
            ('INKLEBERRY_SERVE_BUILD_ID','x'*65),('INKLEBERRY_TOKENIZER_SHA256','secret-invalid-hash')]:
            with self.subTest(name=name,value=value):
                bad=self.check(**{name:value});self.assertEqual(bad.returncode,2)
                self.assertNotIn('must-not-be-logged',bad.stdout+bad.stderr)
                self.assertNotIn('secret-invalid-hash',bad.stdout+bad.stderr)
        self.assertEqual(self.check(INKLEBERRY_SERVE_BUILD_ID='release-abc123').returncode,0)
        self.key.chmod(0o644);self.assertEqual(self.check().returncode,2)
        self.key.chmod(0o600)
        link=self.root/'linked-key';link.symlink_to(self.key)
        self.assertEqual(self.check(INKLEBERRY_API_KEY_FILE=str(link)).returncode,2)
        for data in ['', 'x\ny', 'x\r\n', 'x\x00y', 'x'*257]:
            self.key.write_text(data);self.assertEqual(self.check().returncode,2)

    def test_gateway_managed_requires_explicit_safe_bind_without_credentials(self):
        env=dict(self.env)
        del env['INKLEBERRY_API_KEY_FILE']
        def check(**values):
            return subprocess.run([str(OPTIONS),str(PROVIDER)],env=dict(env,**values),capture_output=True,text=True)
        self.assertEqual(check().returncode,2)  # No implicit anonymous fallback.
        self.assertEqual(check(INKLEBERRY_SERVE_MODE='standalone').returncode,2)
        for mode in ('', 'gateway', 'Gateway-managed', '0'):
            self.assertEqual(check(INKLEBERRY_SERVE_MODE=mode).returncode,2)
        base=dict(INKLEBERRY_SERVE_MODE='gateway-managed')
        self.assertEqual(check(**base).returncode,2)
        for bind in ('', '0.0.0.0', '::', '::1', 'localhost', '127.1', '127.0.0.1 ',
                     '192.168.1.1', '8.8.8.8', '127.0.0.1:8080', '127.0.0.1\n'):
            self.assertEqual(check(**dict(base,INKLEBERRY_SERVE_BIND_ADDRESS=bind)).returncode,2)
        base['INKLEBERRY_SERVE_BIND_ADDRESS']='127.0.0.1'
        self.assertEqual(check(**base).returncode,0)
        for credentials in ({'INKLEBERRY_API_KEY':'must-not-be-logged'},
                            {'INKLEBERRY_API_KEY_FILE':str(self.key)},
                            {'CREDENTIALS_DIRECTORY':str(self.root)}):
            result=check(**dict(base,**credentials))
            self.assertEqual(result.returncode,2)
            self.assertNotIn('must-not-be-logged',result.stdout+result.stderr)
        self.assertEqual(check(**dict(base,INKLEBERRY_SERVE_PREFIX_CACHE='1',
                                     INKLEBERRY_SERVE_HOST_BUDGET_MIB='2048')).returncode,2)

    @unittest.skipUnless(sys.platform=='linux','Packaged composition is Linux-only')
    def test_both_packaged_modes_authentication_and_listener(self):
        bundle=self.root/'auth-bundle';(bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
        shutil.copy2(SERVER,bundle/'bin/inkleberry-serve')
        shutil.copy2(PROVIDER,bundle/'lib/libinkleberry_backend.so.1')
        for mode in ('standalone','gateway-managed'):
            with self.subTest(mode=mode):
                env=dict(self.env,INKLEBERRY_SERVE_MODE=mode,INKLEBERRY_SERVE_PORT='0')
                with socket.socket() as free:
                    free.bind(('127.0.0.1',0));port=free.getsockname()[1]
                env['INKLEBERRY_SERVE_PORT']=str(port)
                if mode=='gateway-managed':
                    del env['INKLEBERRY_API_KEY_FILE']
                    env['INKLEBERRY_SERVE_BIND_ADDRESS']='127.0.0.1'
                if mode=='gateway-managed':
                    for bind in ('0.0.0.0','::','192.168.1.1','localhost',''):
                        bad=subprocess.run([str(bundle/'bin/inkleberry-serve'),'--serve'],
                            env=dict(env,INKLEBERRY_SERVE_BIND_ADDRESS=bind),capture_output=True,timeout=5)
                        self.assertEqual(bad.returncode,2)
                config=subprocess.run([str(bundle/'bin/inkleberry-serve'),'--check-config'],env=env,capture_output=True,text=True)
                self.assertEqual(config.returncode,0,config.stderr)
                self.assertEqual(json.loads(config.stdout)['mode'],mode)
                with (self.root/('stderr-'+mode)).open('w+') as errors:
                    server=subprocess.Popen([str(bundle/'bin/inkleberry-serve'),'--serve'],env=env,stdout=subprocess.DEVNULL,stderr=errors)
                    try:
                        end=time.monotonic()+10
                        while True:
                            try:
                                c=http.client.HTTPConnection('127.0.0.1',port,timeout=1)
                                c.request('GET','/health');r=c.getresponse();r.read();c.close()
                                if r.status==200:break
                            except OSError:pass
                            self.assertIsNone(server.poll())
                            self.assertLess(time.monotonic(),end)
                            time.sleep(.02)
                        # Inspect actual Linux socket, rather than only config intent.
                        rows=Path('/proc/net/tcp').read_text().splitlines()[1:]
                        listeners=[row.split()[1] for row in rows if row.split()[3]=='0A' and
                                   int(row.split()[1].split(':')[1],16)==port]
                        self.assertEqual(listeners,['0100007F:'+format(port,'04X')])
                        for stream in (False,True):
                            for key in (None,'invalid','fixture-secret'):
                                headers={'Content-Type':'application/json'}
                                if key is not None:headers['Authorization']='Bearer '+key
                                c=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
                                c.request('POST','/v1/chat/completions',json.dumps(dict(model='inkling-mini',
                                    messages=[dict(role='user',content='hello')],max_tokens=16,stream=stream)),headers)
                                r=c.getresponse();body=r.read();c.close()
                                expected=200 if (key=='fixture-secret' if mode=='standalone' else key is None) else 401
                                self.assertEqual(r.status,expected,body)
                                if expected==200:
                                    if stream:self.assertIn(b'data: [DONE]',body)
                                    else:self.assertEqual(json.loads(body)['object'],'chat.completion')
                    finally:
                        if server.poll() is None:server.send_signal(signal.SIGTERM)
                        server.wait(timeout=10)
                        self.assertEqual(server.returncode,0)

    def test_vision_requires_explicit_compatible_policy(self):
        self.assertEqual(self.check(INKLEBERRY_SERVE_VISION='1').returncode, 0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_VISION='1',
                                    INKLEBERRY_SERVE_TOOLS='1').returncode, 0)
        for history in ('latest', 'compare'):
            self.assertEqual(self.check(INKLEBERRY_SERVE_VISION='1',
                                        INKLEBERRY_SERVE_VISION_HISTORY=history).returncode, 0)
            self.assertNotEqual(self.check(INKLEBERRY_SERVE_VISION_HISTORY=history).returncode, 0)
        self.assertEqual(self.check(INKLEBERRY_SERVE_VISION='1',
                                    INKLEBERRY_SERVE_VISION_CELLS='5184').returncode, 0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_VISION_CELLS='5184').returncode, 0)
        for cells in ('0', '5185', '4k'):
            self.assertNotEqual(self.check(INKLEBERRY_SERVE_VISION='1',
                                           INKLEBERRY_SERVE_VISION_CELLS=cells).returncode, 0)
        self.assertNotEqual(self.check(INKLEBERRY_SERVE_VISION='1',
                                       INKLEBERRY_SERVE_VISION_CELLS='5184',
                                       INKLEBERRY_SERVE_CONTEXT_TOKENS='4096').returncode, 0)
        for extra in [dict(INKLEBERRY_SERVE_VISION='yes'),
                      dict(INKLEBERRY_SERVE_VISION_HISTORY='unknown'),
                      dict(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB='2048'),
                      dict(INKLEBERRY_SERVE_PROFILE='fixed',INKLEBERRY_MTP_SHA256='2'*64),
                      dict(INKLEBERRY_SERVE_POLICY='throughput')]:
            with self.subTest(extra=extra):
                env=dict(INKLEBERRY_SERVE_VISION='1');env.update(extra)
                self.assertNotEqual(self.check(**env).returncode,0)

    @unittest.skipUnless(sys.platform=='linux','Packaged service composition is Linux-only')
    def test_packaged_vision_bootstrap_uses_initialized_extension(self):
        bundle=self.root/'vision-bundle';(bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
        shutil.copy2(SERVER,bundle/'bin/inkleberry-serve')
        shutil.copy2(PROVIDER,bundle/'lib/libinkleberry_backend.so.1')
        with socket.socket() as free:
            free.bind(('127.0.0.1',0));port=free.getsockname()[1]
        env=dict(self.env,INKLEBERRY_SERVE_VISION='1',INKLEBERRY_SERVE_PORT=str(port))
        with (self.root/'vision-stderr').open('w+') as errors:
            server=subprocess.Popen([str(bundle/'bin/inkleberry-serve'),'--serve'],env=env,stdout=subprocess.DEVNULL,stderr=errors)
            try:
                for attempt in range(100):
                    self.assertIsNone(server.poll(),'Vision bootstrap exited before readiness')
                    try:
                        c=http.client.HTTPConnection('127.0.0.1',port,timeout=1)
                        c.request('GET','/health/ready');r=c.getresponse();r.read();c.close()
                        if r.status==200:break
                    except OSError:pass
                    time.sleep(.02)
                else:self.fail('Vision bootstrap never became ready')
            finally:
                if server.poll() is None:server.send_signal(signal.SIGTERM)
                server.wait(timeout=10)
                self.assertEqual(server.returncode,0)

    def test_systemd_credential_directory_without_environment_specifier(self):
        folder=self.root/'credentials';folder.mkdir()
        key=folder/'api-key';key.write_text('fixture-secret\n');key.chmod(0o600)
        env=dict(self.env,CREDENTIALS_DIRECTORY=str(folder))
        del env['INKLEBERRY_API_KEY_FILE']
        result=subprocess.run([str(OPTIONS),str(PROVIDER)],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        key.chmod(0o644)
        result=subprocess.run([str(OPTIONS),str(PROVIDER)],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        # An explicitly malformed file path must never silently fall back.
        key.chmod(0o600);env['INKLEBERRY_API_KEY_FILE']='%d/api-key'
        result=subprocess.run([str(OPTIONS),str(PROVIDER)],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2)

    def test_notification_datagram(self):
        path=str(self.root/'notify')
        with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as listener:
            listener.bind(path);listener.settimeout(2)
            result=self.check(NOTIFY_SOCKET=path)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(listener.recv(1024),b'READY=1')
        self.assertEqual(self.check(NOTIFY_SOCKET=str(self.root/'absent')).returncode,3)

    @unittest.skipUnless(sys.platform=='linux','Packaged service composition is Linux-only')
    def test_packaged_config_does_not_load_provider_or_follow_mutable_current(self):
        bundle=self.root/'release';(bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
        shutil.copy2(SERVER,bundle/'bin/inkleberry-serve')
        (bundle/'lib/libinkleberry_backend.so.1').write_text('deliberately not an ELF library')
        current=self.root/'current';current.symlink_to(bundle,target_is_directory=True)
        result=subprocess.run([str(current/'bin/inkleberry-serve'),'--check-config'],env=self.env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['status'],'valid')
        self.assertNotIn('fixture-secret',result.stdout+result.stderr)
        result=subprocess.run([str(current/'bin/inkleberry-serve'),'--serve'],env=self.env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)

    @unittest.skipUnless(sys.platform=='linux','Packaged systemd composition is Linux-only')
    def test_ready_watchdog_and_unhealthy_withdrawal_use_actual_server(self):
        bundle=self.root/'bundle';(bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
        shutil.copy2(SERVER,bundle/'bin/inkleberry-serve')
        shutil.copy2(PROVIDER,bundle/'lib/libinkleberry_backend.so.1')
        with socket.socket() as free:
            free.bind(('127.0.0.1',0));port=free.getsockname()[1]
        notify=self.root/'notify';listener=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        listener.bind(str(notify));listener.settimeout(3)
        env=dict(self.env,INKLEBERRY_SERVE_PORT=str(port),NOTIFY_SOCKET=str(notify),WATCHDOG_USEC='200000')
        with (self.root/'stderr').open('w+') as errors:
            server=subprocess.Popen([str(bundle/'bin/inkleberry-serve'),'--serve'],env=env,stdout=subprocess.DEVNULL,stderr=errors)
            try:
                self.assertIn(b'READY=1',listener.recv(1024))
                self.assertEqual(listener.recv(1024),b'WATCHDOG=1')
                c=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
                c.request('POST','/v1/chat/completions',json.dumps(dict(model='inkling-mini',messages=[dict(role='user',content='fault')])),
                    {'Content-Type':'application/json','Authorization':'Bearer fixture-secret'})
                response=c.getresponse();self.assertEqual(response.status,503);response.read();c.close()
                # An unusable session withdraws the pulse, retires its responses and
                # exits 1 by itself, so Restart=on-failure replaces the process.
                server.wait(timeout=5);self.assertEqual(server.returncode,1)
                errors.seek(0)
                self.assertIn('Provider session unusable; exiting so the process is restarted',errors.read())
            finally:
                if server.poll() is None:server.kill();server.wait(timeout=5)
                listener.close()

    @unittest.skipUnless(sys.platform=='linux','Packaged systemd composition is Linux-only')
    def test_sigterm_finishes_admitted_work_and_second_signal_cancels(self):
        bundle=self.root/'bundle';(bundle/'bin').mkdir(parents=True);(bundle/'lib').mkdir()
        shutil.copy2(SERVER,bundle/'bin/inkleberry-serve')
        shutil.copy2(PROVIDER,bundle/'lib/libinkleberry_backend.so.1')
        with socket.socket() as free:
            free.bind(('127.0.0.1',0));port=free.getsockname()[1]
        notify=self.root/'notify';listener=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        listener.bind(str(notify));listener.settimeout(3)
        env=dict(self.env,INKLEBERRY_SERVE_PORT=str(port),NOTIFY_SOCKET=str(notify))
        def notified(text):
            while True:
                message=listener.recv(1024)
                if text in message:return message
        def event(response):  # next SSE data line, skipping blank separators
            while True:
                line=response.readline()
                if not line or line.strip():return line
        with (self.root/'stderr').open('w+') as errors:
            server=subprocess.Popen([str(bundle/'bin/inkleberry-serve'),'--serve'],env=env,stdout=subprocess.DEVNULL,stderr=errors)
            try:
                notified(b'READY=1')
                c=http.client.HTTPConnection('127.0.0.1',port,timeout=10)
                c.request('POST','/v1/chat/completions',json.dumps(dict(model='inkling-mini',
                    messages=[dict(role='user',content='slow')],max_tokens=1024,stream=True)),
                    {'Content-Type':'application/json','Authorization':'Bearer fixture-secret'})
                response=c.getresponse();self.assertEqual(response.status,200)
                self.assertTrue(event(response).startswith(b'data: '))
                # The first signal closes admission only; the stream keeps going.
                server.send_signal(signal.SIGTERM)
                self.assertIn(b'Finishing admitted requests',notified(b'STOPPING=1'))
                # The signal thread notifies systemd before the HTTP loop
                # consumes the stop request. Wait for the loop's transition.
                deadline=time.monotonic()+2
                while True:
                    h=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
                    try:
                        h.request('GET','/health/ready')
                        r=h.getresponse()
                        readiness=(r.status,json.loads(r.read()))
                    finally:
                        h.close()
                    if readiness==(503,{'status':'draining'}):
                        break
                    self.assertEqual(readiness,(200,{'status':'ready'}))
                    self.assertLess(time.monotonic(),deadline,'HTTP loop did not enter draining')
                    time.sleep(.01)
                self.assertTrue(event(response).startswith(b'data: '))
                self.assertIsNone(server.poll())
                # A second signal cancels it: the stream ends without [DONE].
                server.send_signal(signal.SIGTERM)
                notified(b'Cancelling active requests')
                try:rest=response.read()
                except http.client.IncompleteRead as error:rest=error.partial
                except ConnectionResetError:rest=b''
                self.assertNotIn(b'data: [DONE]',rest)
                c.close()
                server.wait(timeout=10);self.assertEqual(server.returncode,0)
            finally:
                if server.poll() is None:server.kill();server.wait(timeout=5)
                listener.close()

    @unittest.skipUnless(sys.platform=='linux','Activation uses Linux coreutils')
    def test_activation_rejects_drift_and_restores_failed_candidate(self):
        home=self.root/'home';base=home/'.local/share/inkleberry/test'
        config=home/'.config/inkleberry';config.mkdir(parents=True)
        (config/'test.env').write_text('fixture');(config/'test.key').write_text('private')
        template=ROOT/'deploy/inkleberry@.service'
        releases=[]
        for label in ['old','new','broken']:
            release=base/'releases'/label;(release/'bin').mkdir(parents=True)
            (release/'share/inkleberry').mkdir(parents=True)
            (release/'bin/inkleberry-serve').write_text(label)
            (release/'bin/inkleberry-serve').chmod(0o755)
            shutil.copy2(template,release/'share/inkleberry/inkleberry@.service')
            paths=['bin/inkleberry-serve','share/inkleberry/inkleberry@.service']
            (release/'SHA256SUMS').write_text(''.join(hashlib.sha256((release/p).read_bytes()).hexdigest()+'  '+p+'\n' for p in paths))
            releases.append(release)
        old,new,broken=releases;(base/'current').symlink_to(old)
        state=self.root/'state';state.write_text('active')
        calls=self.root/'calls';binpath=self.root/'fake-bin';binpath.mkdir()
        fake=binpath/'dispatch';fake.write_text('''#!/usr/bin/env python3
import os,sys
from pathlib import Path
args=sys.argv[1:];tool=Path(sys.argv[0]).name
base=Path(os.environ['FAKE_BASE']);state=Path(os.environ['FAKE_STATE'])
with open(os.environ['FAKE_CALLS'],'a') as out:out.write(tool+' '+' '.join(args)+'\\n')
current=(base/'current').resolve()
if tool=='systemd-run':print('{"status":"valid","port":8080,"profile":"ar"}')
elif tool=='curl':pass
elif tool=='readlink':print(current/'bin/inkleberry-serve')
elif tool=='systemctl':
    action=args[1]
    if action=='show':
        prop=args[args.index('-p')+1]
        print({'FragmentPath':os.environ['FAKE_TEMPLATE'],'MainPID':'123',
               'StatusText':'Serving 127.0.0.1:8080'}[prop])
    elif action=='is-active':sys.exit(0 if state.read_text()=='active' else 3)
    elif action=='is-failed':sys.exit(1)
    elif action=='reset-failed' and state.read_text()=='inactive':sys.exit(1)
    elif action=='stop':state.write_text('inactive')
    elif action=='start':
        if current.name=='broken':sys.exit(1)
        state.write_text('active')
''');fake.chmod(0o755)
        for name in ['systemctl','systemd-run','curl','readlink']:(binpath/name).symlink_to(fake)
        env=dict(os.environ,HOME=str(home),XDG_CONFIG_HOME=str(home/'.config'),PATH=str(binpath)+':'+os.environ['PATH'],
                 FAKE_BASE=str(base),FAKE_STATE=str(state),FAKE_CALLS=str(calls),FAKE_TEMPLATE=str(template))
        def activate(release,checksum=None):
            expected=checksum or hashlib.sha256((release/'SHA256SUMS').read_bytes()).hexdigest()
            return subprocess.run(['sh',str(ROOT/'deploy/activate.sh'),'test',str(release),expected],env=env,capture_output=True,text=True)
        self.assertNotEqual(activate(new,'0'*64).returncode,0)
        self.assertFalse(calls.exists());self.assertEqual((base/'current').resolve(),old)
        self.assertEqual(activate(new).returncode,0)
        self.assertEqual((base/'current').resolve(),new)
        result=activate(broken);self.assertNotEqual(result.returncode,0)
        self.assertEqual((base/'current').resolve(),new);self.assertEqual(state.read_text(),'active')
        self.assertEqual(activate(old).returncode,0)
        self.assertEqual((base/'current').resolve(),old)
        self.assertEqual((config/'test.key').read_text(),'private')

    def test_serving_package_is_allowlisted_and_pinned(self):
        # Exercise the existing package graph with public CPU fixture artifacts.
        from unittest.mock import patch
        version=(ROOT/'VERSION').read_text().strip();build=self.root/'build';build.mkdir()
        for name in ['inkleberry','libinkleberry.so.'+version,'libinkleberry.a',
            'inkleberry-generate','libinkleberry_backend.so.1','libinkleberry-cuda.a',
            'libinkleberry-gpu.a','libinkleberry-infer.a']:(build/name).write_bytes(b'fixture')
        shutil.copy2(SERVER,build/'serve')
        (build/'cuda-profile.json').write_text(json.dumps(profile('120a')))
        (build/'PRIVATE.key').write_text('must-never-be-packaged')
        source=dict(source_revision='a'*40,mode='test-fixture',association='CPU fixture only',source_files={'file':'0'*64})
        with patch('release.platform.system',return_value='Linux'),patch('release.verify_source',return_value=source):
            archive=release.package('runtime',self.root/'archives',gpu=True,build_root=build,
                serving=True,source_revision='a'*40,serve_binary=build/'serve')
            import tarfile
            with tarfile.open(archive) as tar:
                names=tar.getnames();prefix=names[0].split('/')[0]
                self.assertTrue(any(n.endswith('/bin/inkleberry-serve') for n in names))
                self.assertFalse(any(n.endswith(('.key','.py','.safetensors')) for n in names))
                manifest=json.load(tar.extractfile(prefix+'/MANIFEST.json'))
                for name,value in manifest['files'].items():
                    self.assertEqual(hashlib.sha256(tar.extractfile(prefix+'/'+name).read()).hexdigest(),value)
                identity=json.load(tar.extractfile(prefix+'/SERVING.json'))
                pin=json.loads((ROOT/'config/serving-dependencies.json').read_text())['dependencies'][0]
                self.assertEqual(identity['transport_version'],pin['version'])
                self.assertEqual(identity['transport_source_revision'],pin['commit'])
                sums=tar.extractfile(prefix+'/SHA256SUMS').read().decode()
                self.assertIn('  bin/inkleberry-serve\n',sums)
                self.assertIn('  SERVING.json\n',sums)
        with self.assertRaises(ValueError):release.package('runtime',self.root/'bad',serving=True)


if __name__=='__main__':unittest.main()
