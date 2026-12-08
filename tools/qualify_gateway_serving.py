#!/usr/bin/env python3
"""Isolated actual-HS gateway qualification against an extracted serving bundle.

No production files, services or routes are changed. HS_ROOT is a private fixture;
only credential setup's root check is bypassed, like HS's own fixtures. The gateway
server itself runs as an unmodified separate process. CPU doubles are explicit.
"""
import argparse
import contextlib
from collections import Counter
import hashlib
import http.client
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import time

from qualify_http import metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request(port, body=None, key=None, path='/v1/chat/completions'):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=15)
    headers = {'Content-Type': 'application/json'}
    if key is not None:
        headers['Authorization'] = 'Bearer ' + key
    c.request('GET' if body is None else 'POST', path,
              None if body is None else json.dumps(body), headers)
    return c, c.getresponse()


def read(port, body=None, key=None, path='/v1/chat/completions'):
    c, r = request(port, body, key, path)
    try:
        return r.status, r.read()
    finally:
        c.close()


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def wait_ready(port, process, path):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError('Owned qualification process exited before readiness')
        try:
            if read(port, path=path)[0] == 200:
                return
        except OSError:
            pass
        time.sleep(.05)
    raise ValueError('Owned process readiness timeout')


def stop(process):
    if process is not None and process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
            raise ValueError('Owned process did not terminate cleanly')
    if process is not None and process.returncode != 0:
        raise ValueError('Owned process exited unsuccessfully')


def qualify(a):
    if sys.platform != 'linux':
        raise ValueError('Extracted serving composition requires Linux')
    if digest(a.gateway_source) != a.gateway_sha256:
        raise ValueError('Gateway source differs from explicitly reviewed pin')
    manifest = json.loads((a.bundle/'MANIFEST.json').read_text())
    for name, checksum in manifest['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe bundle manifest path')
        if digest(a.bundle/name) != checksum:
            raise ValueError('Extracted bundle checksum mismatch')
    identity=json.loads((a.bundle/'SERVING.json').read_text())
    if identity['source_revision'] != a.source_revision:
        raise ValueError('Bundle source revision differs from qualification pin')
    server = a.bundle/'bin/inkleberry-serve'
    if not a.cpu_double:
        raise ValueError('This initial schedule uses a paced CPU double; native qualification is separate')
    report = dict(passed=False, provider='cpu-public-ABI-double', packaged=True,
                  gateway_sha256=a.gateway_sha256, source_revision=a.source_revision,
                  manifest_sha256=digest(a.bundle/'MANIFEST.json'),
                  server_sha256=digest(server), provider_sha256=digest(a.bundle/'lib/libinkleberry_backend.so.1'),
                  checks=[], skipped=['native GPU/model inference; no free device reserved'],
                  commands=[['inkleberry-serve', '--check-config'], ['inkleberry-serve', '--serve'],
                            ['python3', '-I', '-B', 'hs-gateway', 'serve', '--port', '<isolated>']],
                  environment=dict(INKLEBERRY_SERVE_MODE='gateway-managed',
                                   INKLEBERRY_SERVE_BIND_ADDRESS='127.0.0.1',
                                   INKLEBERRY_SERVE_PROFILE='ar', INKLEBERRY_SERVE_CONTEXT_TOKENS='8192',
                                   INKLEBERRY_SERVE_POLICY='latency', backend_api_key=False))
    backend = gateway = None
    old_root = os.environ.get('HS_ROOT')
    with tempfile.TemporaryDirectory(prefix='ifn-gateway-') as tmp:
        root = Path(tmp); root.chmod(0o700)
        (root/'run/hs-gateway').mkdir(parents=True)
        backend_log = (a.output/'backend.log').open('x')
        gateway_log = (a.output/'gateway.log').open('x')
        try:
            env = {k:v for k,v in os.environ.items() if not k.startswith(
                ('INKLEBERRY_', 'WATCHDOG_', 'NOTIFY_SOCKET', 'CREDENTIALS_DIRECTORY', 'HS_ROOT'))}
            bp, gp = free_port(), free_port()
            while gp == bp:
                gp = free_port()
            env.update(INKLEBERRY_SERVE_MODE='gateway-managed', INKLEBERRY_SERVE_BIND_ADDRESS='127.0.0.1',
                       INKLEBERRY_SERVE_PORT=str(bp), INKLEBERRY_SERVE_MODEL=str(a.model),
                       INKLEBERRY_SERVE_DEADLINE_MS='30000',
                       INKLEBERRY_TOKENIZER_SHA256=digest(a.model/'tokenizer.json'),
                       INKLEBERRY_WEIGHTS_SHA256='1'*64,
                       CUDA_VISIBLE_DEVICES='GPU-00000000-0000-0000-0000-000000000000')
            config = subprocess.run([str(server), '--check-config'], env=env, capture_output=True, check=True)
            report['validated_configuration'] = json.loads(config.stdout)
            def launch():
                p = subprocess.Popen([str(server), '--serve'], env=env,
                                     stdout=subprocess.DEVNULL, stderr=backend_log)
                try:
                    wait_ready(bp, p, '/health')
                except BaseException:
                    stop(p)
                    raise
                return p
            gateway_env = env
            standalone_key = secrets.token_hex(32)
            key_file = root/'standalone-key'
            key_file.write_text(standalone_key); key_file.chmod(0o600)
            env = dict(gateway_env, INKLEBERRY_SERVE_MODE='standalone',
                       INKLEBERRY_API_KEY_FILE=str(key_file))
            backend = launch()
            ordinary = dict(model='inkling-mini',messages=[dict(role='user',content='hello')],max_tokens=16)
            for stream in (False,True):
                for token in (None, 'invalid', standalone_key):
                    status, raw = read(bp,dict(ordinary,stream=stream),token)
                    expected = 200 if token == standalone_key else 401
                    if status != expected:raise ValueError('Extracted standalone authentication failed')
                    if status == 200 and stream and b'data: [DONE]' not in raw:
                        raise ValueError('Standalone stream incomplete')
                    if status == 200 and not stream and json.loads(raw).get('object') != 'chat.completion':
                        raise ValueError('Standalone response incomplete')
            report['checks'].append('extracted-standalone-valid-missing-invalid-keys-JSON-SSE')
            stop(backend); backend = None
            env = gateway_env
            backend = launch()
            rows = Path('/proc/net/tcp').read_text().splitlines()[1:]
            binds = [r.split()[1] for r in rows if r.split()[3] == '0A' and
                     int(r.split()[1].split(':')[1], 16) == bp]
            if binds != ['0100007F:'+format(bp, '04X')]:
                raise ValueError('Actual backend listener is not IPv4 loopback-only')
            report['checks'].append('actual-loopback-listener')
            os.environ['HS_ROOT'] = str(root)
            loader = importlib.machinery.SourceFileLoader('ifn_reviewed_hs_gateway', str(a.gateway_source))
            spec = importlib.util.spec_from_loader(loader.name, loader)
            module = importlib.util.module_from_spec(spec); loader.exec_module(module)
            module.need_root = lambda verb: None  # Private fixture setup only.
            def cli(*args):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    result = module.main(list(args))
                if result not in (0, None):
                    raise ValueError('Private HS fixture credential setup failed')
                return out.getvalue().strip()
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            alias = 'inkling-mini'
            write(root/'etc/herding-sparks/infer/mini.json', dict(schema_version=1,service=alias,
                  server=dict(alias=alias, host='127.0.0.1', port=bp, context=8192)))
            pd = root/'opt/herding-sparks/policy/gateway'
            write(pd/'capacity/inkling-mini.json', dict(schema_version=1, service=alias,
                  admission_capacity=1, evidence=['20261014T142129Z-105e9067']))
            policy = dict(schema_version=1, name='qualify', services=[alias], max_tokens=128,
                          max_concurrent_streams=1, queue=0, max_prompt_tokens=128)
            write(pd/'qualify.json', policy)
            cli('principal','create','qualify','--policy','qualify')
            key = cli('key','create','qualify')
            quota = dict(policy, name='quota', node_tokens_per_day=1)
            write(pd/'quota.json',quota)
            cli('principal','create','quota','--policy','quota')
            quota_key = cli('key','create','quota')
            genv = dict(env, HS_ROOT=str(root))
            gateway = subprocess.Popen([sys.executable,'-I','-B',str(a.gateway_source),'serve','--port',str(gp)],
                                       env=genv, stdout=gateway_log, stderr=gateway_log)
            wait_ready(gp, gateway, '/hs-gateway/health')
            body = dict(model=alias,messages=[dict(role='user',content='hello')],max_tokens=16,temperature=0)
            def snapshot():
                status, raw = read(bp,path='/metrics')
                if status != 200:raise ValueError('Backend metrics unavailable')
                return metrics(raw.decode())
            def idle():
                deadline=time.monotonic()+10
                while True:
                    m=snapshot()
                    if (not m['ifn_serving_retained_jobs'] and not m['ifn_serving_active_jobs'] and
                            not m['ifn_serving_queued_jobs'] and
                            m['ifn_serving_jobs_admitted_total']==m['ifn_serving_jobs_retired_total']):
                        return m
                    if time.monotonic()>deadline:raise ValueError('Backend did not reach retirement checkpoint')
                    time.sleep(.01)
            def rejected(doc, status, token=key, path='/v1/chat/completions'):
                before = snapshot()
                got, raw = read(gp,doc,token,path)
                if got != status:raise ValueError('Unexpected gateway refusal status: '+str(got))
                after = snapshot()
                for name in ('ifn_http_chat_requests_total','ifn_serving_jobs_admitted_total'):
                    if after[name] != before[name]:
                        raise ValueError('Gateway refused request reached backend HTTP or admission')
                return raw
            rejected(body,401,None);rejected(body,401,'invalid')
            rejected(dict(body,model='not-entitled'),403)
            budget = rejected(dict(body,max_tokens=129),400)
            if json.loads(budget)['error']['code'] != 'max_tokens_exceeded':raise ValueError('Wrong output-budget refusal')
            prompt = rejected(dict(body,messages=[dict(role='user',content='x '*256)]),400)
            if json.loads(prompt)['error']['code'] != 'prompt_too_long':raise ValueError('Canonical prompt count not enforced')
            rejected(body,404,path='/tokenize')
            report['checks'] += ['HS-authentication-before-backend','HS-authorization',
                                 'HS-output-budget','HS-canonical-prompt-limit','tokenize-not-public']
            for stream in (False,True):
                status, raw = read(gp,dict(body,stream=stream),key)
                if status != 200 or (stream and b'data: [DONE]' not in raw):
                    raise ValueError('Gateway inference response failed')
                if not stream and json.loads(raw).get('object') != 'chat.completion':
                    raise ValueError('Incomplete regular response')
            report['checks'] += ['regular-response','streaming-response','client-authorization-not-forwarded']
            if read(gp,body,quota_key)[0] != 200:raise ValueError('First quota request failed')
            raw = rejected(body,429,quota_key)
            if json.loads(raw)['error']['code'] != 'quota_exceeded':raise ValueError('Daily quota not enforced')
            report['checks'].append('HS-daily-token-quota')
            slow = dict(body,messages=[dict(role='user',content='slow')],stream=True,max_tokens=128)
            c, r = request(gp,slow,key)
            try:
                if r.status != 200:raise ValueError('Slow stream not accepted')
                deadline = time.monotonic()+10
                while True:
                    line = r.readline()
                    if b'"content":"x"' in line or b'"content": "x"' in line:break
                    if not line or time.monotonic()>deadline:raise ValueError('No observed slow output')
                limit = rejected(body,429)
                if json.loads(limit)['error']['code'] != 'queue_full':raise ValueError('Wrong concurrency refusal')
                cancelled = snapshot()['ifn_serving_jobs_total{outcome="cancelled"}']
                if c.sock:
                    c.sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0))
            finally:
                r.close();c.close()
            deadline = time.monotonic()+10
            while True:
                m = snapshot()
                if not m['ifn_serving_retained_jobs'] and m['ifn_serving_jobs_admitted_total']==m['ifn_serving_jobs_retired_total']:
                    if m['ifn_serving_jobs_total{outcome="cancelled"}'] <= cancelled:raise ValueError('Disconnect did not cancel backend')
                    break
                if time.monotonic()>deadline:raise ValueError('Disconnected backend did not retire')
                time.sleep(.01)
            report['checks'] += ['HS-concurrency-quota','observed-stream-disconnect-cancellation','safe-retirement']
            if read(gp,body,key)[0] != 200:raise ValueError('Post-cancellation recovery failed')
            report['before_restart_metrics']=idle()
            stop(backend);backend=None
            if read(gp,body,key)[0] != 503:raise ValueError('Stopped backend was not unavailable')
            backend=launch()
            if read(gp,body,key)[0] != 200:raise ValueError('Backend restart recovery failed')
            report['checks'].append('backend-restart-recovery')
            report['final_backend_metrics']=idle()
            report['passed']=True
        finally:
            cleanup_errors=[]
            for process in (gateway,backend):
                try:
                    stop(process)
                except Exception as error:
                    cleanup_errors.append(type(error).__name__)
            report['clean_shutdown']=not cleanup_errors
            report['process_exit_codes']=[None if p is None else p.returncode for p in (gateway,backend)]
            if cleanup_errors:report['passed']=False
            backend_log.close();gateway_log.close()
            audit=[]; non_json=[]
            for line in (a.output/'gateway.log').read_text().splitlines():
                try:
                    audit.append(json.loads(line))
                except ValueError:
                    non_json.append(line)
            report['gateway_non_json_stderr_lines']=len(non_json)
            report['gateway_reset_warning']=any('ConnectionResetError' in line for line in non_json)
            report['gateway_audit_status_counts']=dict(Counter(str(row['status']) for row in audit
                if row.get('event')=='request' and 'status' in row))
            if any(row.get('event')=='monitor_failed' for row in audit):
                report['passed']=False
                cleanup_errors.append('GatewayMonitorFailure')
            if old_root is None:os.environ.pop('HS_ROOT',None)
            else:os.environ['HS_ROOT']=old_root
            (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
            if cleanup_errors:raise ValueError('Qualification cleanup failed')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('gateway-source','bundle','model','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gateway-sha256',required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--cpu-double',action='store_true')
    a=p.parse_args()
    for name in ('gateway_source','bundle','model','output'):
        setattr(a,name,getattr(a,name).resolve())
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    result=qualify(a)
    print(json.dumps(dict(passed=result['passed'],checks=len(result['checks']),report=str(a.output/'result.json'))))


if __name__=='__main__':main()
