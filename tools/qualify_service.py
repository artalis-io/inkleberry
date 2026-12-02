#!/usr/bin/env python3
"""Isolated Linux user-systemd crash, activation and rollback qualification.

Requires an already extracted, independently verified serving release. No host
provisioning, shared template replacement, model changes or existing unit changes.
Run through run_cuda_smoke.py for a native provider. The cleanup timer is independent
of this controller so a killed controller cannot leave the test GPU worker running.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time


def command(*args, check=True, timeout=360):
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=timeout)


def ctl(*args, **kwargs):
    return command('systemctl', '--user', *args, **kwargs)


def sums(path):
    return hashlib.sha256((path/'SHA256SUMS').read_bytes()).hexdigest()


def reseal(path):
    # Deliberately broken, private test artifact; never a production release.
    lines=(path/'SHA256SUMS').read_text().splitlines()
    (path/'SHA256SUMS').write_text(''.join(
        hashlib.sha256((path/line.split('  ',1)[1]).read_bytes()).hexdigest()+
        '  '+line.split('  ',1)[1]+'\n' for line in lines))


def request(port, key, chat=False, path=None):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=45)
    try:
        body=None if not chat else json.dumps(dict(model='inkling-mini',
            messages=[dict(role='user',content='What is 2 + 2? Answer briefly.')],
            max_tokens=32,temperature=0))
        c.request('POST' if chat else 'GET', path or ('/v1/chat/completions' if chat else '/health/ready'),
                  body, {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        r=c.getresponse();data=r.read()
        if r.status!=200: raise RuntimeError('Unexpected HTTP status: '+str(r.status))
        if chat:
            result=json.loads(data)
            if not result.get('choices'):raise RuntimeError('Missing generation')
            return hashlib.sha256(json.dumps(result['choices'][0]['message'],sort_keys=True).encode()).hexdigest()
        return data
    finally:c.close()


def verified_release(path, expected):
    path=path.resolve(strict=True)
    if sums(path)!=expected:raise RuntimeError('Trusted manifest mismatch')
    subprocess.run(['sha256sum','--check','--strict','--status','SHA256SUMS'],cwd=path,check=True)
    return path


def validate_report(report):
    expected=['initial','crash-restart','bad-checksum-refused','failed-start-rollback','upgrade','rollback','clean-stop-start']
    if report.get('previous_release_supplied'):expected.insert(expected.index('rollback'),'candidate-crash-restart')
    if not report.get('passed') or not report.get('cleanup_worker_stopped') or [e['step'] for e in report['events']]!=expected:
        raise ValueError('Incomplete service recovery receipt')
    initial,restarted=report['events'][:2]
    if initial['MainPID']==restarted['MainPID'] or int(restarted['NRestarts'])<1 or not restarted.get('http_unready_observed'):
        raise ValueError('Crash/restart readiness transition not established')
    for event in report['events']:
        if 'MainPID' in event and (event['ActiveState']!='active' or int(event['MainPID'])<=0):
            raise ValueError('Unhealthy serving event')
    if report.get('previous_release_supplied'):
        upgrade=next(e for e in report['events'] if e['step']=='upgrade')
        recovered=next(e for e in report['events'] if e['step']=='candidate-crash-restart')
        if (upgrade['MainPID']==recovered['MainPID'] or
                int(recovered['NRestarts'])<=int(upgrade['NRestarts']) or not recovered.get('http_unready_observed')):
            raise ValueError('Candidate crash recovery not established')
    if len(report.get('probe_sha256',''))!=64:raise ValueError('Missing deterministic recovery probe')
    if report.get('previous_release_supplied') and set(report.get('releases',{}))!={'previous','candidate'}:
        raise ValueError('Missing upgrade/rollback release identities')
    if 'releases' in report:
        releases=report['releases']
        for event in report['events']:
            if 'MainPID' not in event:continue
            expected=releases['candidate' if event['step'] in ('upgrade','candidate-crash-restart') else 'previous']
            if event.get('release_sums_sha256')!=expected['sums_sha256']:
                raise ValueError('Wrong release selected during recovery')
        for release in releases.values():
            if len(release.get('sums_sha256',''))!=64 or not release.get('source'):
                raise ValueError('Missing release identity')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',required=True,type=Path)
    p.add_argument('--sums-sha256',required=True)
    p.add_argument('--previous-release',type=Path)
    p.add_argument('--previous-sums-sha256')
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--tokenizer-sha256',required=True)
    p.add_argument('--weights-sha256',required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--prefix-cache',action='store_true')
    p.add_argument('--host-budget-mib',type=int,default=2048)
    a=p.parse_args()
    if bool(a.previous_release)!=bool(a.previous_sums_sha256):
        p.error('Previous release and trusted sums hash must be supplied together')
    if sys.platform!='linux':p.error('Linux required')
    if not 1<=a.host_budget_mib<=1048576:p.error('Invalid host budget')
    if os.environ.get('INKLEBERRY_TEST_GPU_UUID')!=a.gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:
        p.error('Run through the explicitly approved idle-GPU guard')
    release=verified_release(a.release,a.sums_sha256);model=a.model.resolve(strict=True)
    previous=verified_release(a.previous_release,a.previous_sums_sha256) if a.previous_release else release
    ctl('show-environment');command('systemd-run','--user','--version')
    name='qualify-'+secrets.token_hex(5);unit='inkleberry@'+name+'.service'
    timer='inkleberry-cleanup-'+name
    config_home=Path(os.environ.get('XDG_CONFIG_HOME',Path.home()/'.config'))
    base=Path.home()/'.local/share/inkleberry'/name
    env=config_home/'inkleberry'/ (name+'.env');keyfile=env.with_suffix('.key')
    fragment=config_home/'systemd/user'/unit
    key=secrets.token_urlsafe(32);events=[];timer_created=False
    report=dict(passed=False,instance=name,gpu=a.gpu,events=events,
                release_sums_sha256=a.sums_sha256,
                source=json.loads((release/'SERVING.json').read_text()),
                previous_release_supplied=bool(a.previous_release),reboot_executed=False,prefix_cache=a.prefix_cache,host_budget_mib=a.host_budget_mib)
    report['releases']={label:dict(sums_sha256=sums(path),source=json.loads((path/'SERVING.json').read_text()))
                        for label,path in [('previous',previous),('candidate',release)]}
    if any(x.exists() or x.is_symlink() for x in (base,env,keyfile,fragment)):
        raise RuntimeError('Isolation path conflict')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    def activate(path, expected=None, success=True):
        result=command('sh',str(path/'share/inkleberry/activate.sh'),name,str(path),
                       expected or sums(path),check=False,timeout=420)
        if (result.returncode==0)!=success:
            raise RuntimeError('Activation outcome unexpected: '+result.stderr[-2000:])
    def state():
        text=ctl('show',unit,'-p','MainPID','-p','NRestarts','-p','MemoryCurrent',
                 '-p','CPUUsageNSec','-p','ActiveState',check=False).stdout
        return dict(line.split('=',1) for line in text.splitlines() if '=' in line)
    expected_probe=None
    def probe():
        nonlocal expected_probe
        observed=request(port,key,True)
        if expected_probe is None:expected_probe=observed
        if observed!=expected_probe:raise RuntimeError('Post-recovery deterministic probe changed')
        report['probe_sha256']=observed
        if a.prefix_cache:
            from qualify_http import metrics
            if metrics(request(port,key,path='/metrics').decode())['ifn_serving_prefix_cache_enabled']!=1:
                raise RuntimeError('Recovered service lost cache configuration')
    def ready(expected,previous_pid=None):
        started=time.monotonic();end=started+330;saw_unready=False
        while time.monotonic()<end:
            v=state()
            available=True
            try:request(port,key)
            except (OSError,RuntimeError):available=False;saw_unready=True
            if available and v['ActiveState']=='active' and v['MainPID']!='0' and v['MainPID']!=previous_pid:
                if previous_pid and not saw_unready:raise RuntimeError('Missing HTTP readiness interruption')
                executable=Path('/proc')/v['MainPID']/'exe'
                if executable.resolve(strict=True)!=(expected/'bin/inkleberry-serve').resolve(strict=True):
                    raise RuntimeError('Running executable differs from selected release')
                return dict(v,http_unready_observed=saw_unready,recovery_seconds=time.monotonic()-started,
                            release_sums_sha256=sums(expected))
            time.sleep(.5)
        raise RuntimeError('Readiness timed out')
    try:
        (base/'releases').mkdir(parents=True);env.parent.mkdir(parents=True,exist_ok=True)
        fragment.parent.mkdir(parents=True,exist_ok=True)
        versions=[]
        for label,source in [('a',previous),('b',release),('broken',release)]:
            dest=base/'releases'/label;shutil.copytree(source,dest,symlinks=True);versions.append(dest)
        first,second,broken=versions
        (broken/'lib/libinkleberry_backend.so.1').write_text('Intentional invalid provider for recovery drill\n')
        reseal(broken)
        values=dict(INKLEBERRY_SERVE_MODEL=str(model),INKLEBERRY_SERVE_PROFILE='ar',
            INKLEBERRY_SERVE_PORT=str(port),CUDA_VISIBLE_DEVICES=a.gpu,
            INKLEBERRY_TOKENIZER_SHA256=a.tokenizer_sha256,INKLEBERRY_WEIGHTS_SHA256=a.weights_sha256)
        if a.prefix_cache:values.update(INKLEBERRY_SERVE_PREFIX_CACHE='1',INKLEBERRY_SERVE_HOST_BUDGET_MIB=str(a.host_budget_mib))
        if os.environ.get('LD_LIBRARY_PATH'):values['LD_LIBRARY_PATH']=os.environ['LD_LIBRARY_PATH']
        if any(any(ch in v for ch in '\n\r"\\%') for v in values.values()):
            raise RuntimeError('Unsupported EnvironmentFile value; use a simple isolated path')
        env.write_text(''.join(k+'="'+v+'"\n' for k,v in values.items()));env.chmod(0o600)
        keyfile.write_text(key+'\n');keyfile.chmod(0o600)
        shutil.copyfile(first/'share/inkleberry/inkleberry@.service',fragment)
        ctl('daemon-reload')
        command('systemd-run','--user','--quiet','--collect','--on-active=20min',
                '--unit='+timer,shutil.which('systemctl'),'--user','stop',unit)
        timer_created=True
        activate(first);v=ready(first);probe();events.append(dict(step='initial',**v))
        old=v['MainPID'];ctl('kill','--kill-who=main','--signal=SIGKILL',unit)
        v=ready(first,old);probe()
        if int(v['NRestarts'])<1:raise RuntimeError('Crash did not use restart policy')
        events.append(dict(step='crash-restart',**v))
        old=v['MainPID'];activate(second,'0'*64,False)
        if state()['MainPID']!=old:raise RuntimeError('Bad checksum disturbed active worker')
        events.append(dict(step='bad-checksum-refused'))
        activate(broken,success=False);v=ready(first);probe()
        if (base/'current').resolve()!=first:raise RuntimeError('Failed activation did not roll back')
        events.append(dict(step='failed-start-rollback',**v))
        activate(second);probe();v=ready(second);events.append(dict(step='upgrade',**v))
        if a.previous_release:
            old=v['MainPID'];ctl('kill','--kill-who=main','--signal=SIGKILL',unit)
            v=ready(second,old);probe();events.append(dict(step='candidate-crash-restart',**v))
        activate(first);probe();events.append(dict(step='rollback',**ready(first)))
        ctl('stop',unit)
        if state()['MainPID']!='0':raise RuntimeError('Clean stop left worker')
        ctl('start',unit);v=ready(first);probe();events.append(dict(step='clean-stop-start',**v))
        report['passed']=True
    finally:
        # Unit name is unique and created by this invocation. Never stop another instance.
        if fragment.exists():ctl('stop',unit,check=False,timeout=100)
        stopped=state().get('MainPID','0')=='0'
        report['cleanup_worker_stopped']=stopped
        report['passed']=report['passed'] and stopped
        if stopped:
            if timer_created:
                ctl('stop',timer+'.timer',timer+'.service',check=False,timeout=30)
            fragment.unlink(missing_ok=True);env.unlink(missing_ok=True);keyfile.unlink(missing_ok=True)
            ctl('daemon-reload',check=False);ctl('reset-failed',unit,check=False)
            shutil.rmtree(base,ignore_errors=True)
        # If stopping failed, leave the independent timer and unit intact for
        # its bounded retry and operator inspection, rather than hiding the worker.
        a.output.parent.mkdir(parents=True,exist_ok=True)
        if report['passed']:
            try:validate_report(report)
            except ValueError as error:report.update(passed=False,validation_error=str(error))
        a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],report=str(a.output))))
    if not report['passed']:raise RuntimeError('Service qualification/cleanup failed')


if __name__=='__main__':main()
