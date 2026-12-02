#!/usr/bin/env python3
"""Run the pinned real Pi client in a disposable macOS sandbox; no installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
from process_tree import run


def endpoint(value):
    u = urlsplit(value)
    if (u.scheme != 'http' or u.hostname not in ('localhost', '127.0.0.1') or
            not u.port or u.path != '/v1' or u.username or u.password or u.query or u.fragment):
        raise ValueError('Use an explicit loopback HTTP port and /v1, without credentials')
    return u


def sandbox(output, client, node, script, port):
    # The agent can read public dependencies, but no personal files. Children
    # inherit the sandbox; writes and networking stay within this test boundary.
    quote = json.dumps
    reads = [client, node.parent, node.parent.parent/'lib/node_modules/npm', script.parent]
    ancestors = set()
    for p in [output, *reads]:
        ancestors.update(p.parents)
    return '\n'.join([
        '(version 1)', '(allow default)',
        '(deny file-read* (subpath "/Users") (subpath "/home") (subpath "/Volumes"))',
        '(deny file-write*)',
        '(allow file-read-metadata (subpath "/Users") (subpath "/home") (subpath "/Volumes"))',
        '(allow file-read* ' + ' '.join('(literal '+quote(str(p))+')' for p in sorted(ancestors)) + ')',
        '(allow file-read* ' + ' '.join('(subpath '+quote(str(p))+')' for p in reads) + ')',
        '(allow file-read* file-write* (subpath '+quote(str(output))+') (literal "/dev/null"))',
        '(deny network*)',
        '(allow network-outbound (remote ip "localhost:'+str(port)+'"))', ''])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', required=True)
    p.add_argument('--key-file', type=Path, required=True, help='Ephemeral qualification key, not a production key')
    p.add_argument('--client-root', type=Path, required=True, help='Directory containing node_modules/@mariozechner/pi-coding-agent')
    p.add_argument('--node', type=Path, default=Path(shutil.which('node') or '/nonexistent'))
    p.add_argument('--rg', type=Path, default=Path(shutil.which('rg') or '/nonexistent'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--timeout', type=int)
    p.add_argument('--suite', choices=('smoke','reliability','long-context'), default='smoke')
    p.add_argument('--counter',type=Path,help='Existing public context-token counter for long-context grading')
    p.add_argument('--tokenizer',type=Path,help='External tokenizer.json for independent long-context counts')
    p.add_argument('--cancel-policy', choices=('preserve','abandon-no-tools'), default='preserve',
                   help='Explicit reliability client policy; preserve is the frozen baseline')
    p.add_argument('--recovery-policy',choices=('stop','correct-once'),default='stop',
                   help='Opt-in bounded Pi tool-loop correction; stop preserves the baseline')
    a = p.parse_args()
    if a.suite != 'reliability' and a.recovery_policy != 'stop':
        p.error('--recovery-policy is only supported by the reliability suite')
    if a.suite != 'reliability' and a.cancel_policy != 'preserve':
        p.error('--cancel-policy is only supported by the reliability suite')
    if a.timeout is None:
        a.timeout=600 if a.suite in ('reliability','long-context') else 300
    u = endpoint(a.base_url)
    if sys.platform != 'darwin' or not Path('/usr/bin/sandbox-exec').is_file():
        p.error('This supervisor requires macOS sandbox-exec; use tools/pi/Dockerfile for a contained Linux client')
    if not 10 <= a.timeout <= 900:
        p.error('Timeout must be 10–900 seconds')
    client, node, rg = a.client_root.resolve(), a.node.resolve(), a.rg.resolve()
    scripts={'smoke':'qualify.mjs','reliability':'reliability.mjs','long-context':'long_context.mjs'}
    script = Path(__file__).resolve().parent/'pi'/scripts[a.suite]
    package = client/'node_modules/@mariozechner/pi-coding-agent/package.json'
    if json.loads(package.read_text())['version'] != '0.73.1':
        p.error('Install Pi 0.73.1 into a separate client directory first')
    if not node.is_file() or not rg.is_file():
        p.error('Existing Node.js and ripgrep executables are required; nothing is downloaded')
    if a.suite=='long-context' and (not a.counter or not a.tokenizer or not a.counter.is_file() or not a.tokenizer.is_file()):
        p.error('Long-context grading requires an existing counter and external tokenizer')
    key = a.key_file.read_bytes()
    if not key.strip() or len(key) > 257:
        p.error('Invalid qualification credential')
    output = a.output.absolute()
    if any(c in str(output) for c in '\n\r\x00'):
        p.error('Invalid output path')
    output.mkdir(mode=0o700)  # Fail if it exists: never overwrite evidence or source.
    output = output.resolve()
    for name in ('state', 'home', 'tmp', 'bin'):
        (output/name).mkdir()
    (output/'api-key').write_bytes(key)
    (output/'api-key').chmod(0o600)
    shutil.copy2(rg, output/'bin/rg')
    profile = output/'sandbox.sb'
    profile.write_text(sandbox(output, client, node, script, u.port))
    env = dict(PATH=str(output/'bin')+':'+str(node.parent)+':/usr/bin:/bin', HOME=str(output/'home'),
        TMPDIR=str(output/'tmp'), PI_OFFLINE='1', PI_TELEMETRY='0',
        IFN_PI_CLIENT_ROOT=str(client), IFN_PI_BASE_URL=a.base_url,
        IFN_PI_STATE=str(output/'state'), IFN_PI_WORKSPACE=str(output/'project'),
        IFN_PI_KEY_FILE=str(output/'api-key'), IFN_PI_CANCEL_POLICY=a.cancel_policy,
        IFN_PI_RECOVERY_POLICY=a.recovery_policy)
    if a.suite=='reliability':
        npm=node.parent/'npm'
        preflight=subprocess.run(['/usr/bin/sandbox-exec','-f',str(profile),str(npm),'--version'],
            env=env,cwd=output,capture_output=True,text=True,timeout=10)
        (output/'npm-preflight.log').write_text(preflight.stdout+preflight.stderr)
        if preflight.returncode:
            p.error('npm is not usable inside the qualification sandbox; see npm-preflight.log')
    provenance = dict(client_version='0.73.1', node_sha256=hashlib.sha256(node.read_bytes()).hexdigest(),
        rg_sha256=hashlib.sha256(rg.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        cancellation_policy=a.cancel_policy,recovery_policy=a.recovery_policy,
        reliability_policy_sha256=hashlib.sha256((script.parent/'reliability_policy.mjs').read_bytes()).hexdigest(),
        cancelled_turn_sha256=hashlib.sha256((script.parent/'cancelled_turn.mjs').read_bytes()).hexdigest(),
        package_sha256=hashlib.sha256(package.read_bytes()).hexdigest())
    if a.suite=='long-context':
        provenance.update(counter_sha256=hashlib.sha256(a.counter.read_bytes()).hexdigest(),
                          tokenizer_sha256=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest())
    (output/'client.json').write_text(json.dumps(provenance, indent=2)+'\n')
    with (output/'client.log').open('x') as log:
        try:
            result = run(['/usr/bin/sandbox-exec', '-f', str(profile), str(node), str(script)],
                         stdout=log, stderr=subprocess.STDOUT, env=env, timeout=a.timeout, cwd=output)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            (output/'supervisor.json').write_text(json.dumps(dict(passed=False,error=type(error).__name__))+'\n')
            return 1
    if a.suite=='long-context':
        from grade_long_pi import grade
        result_grade=grade(output,a.counter.resolve(),a.tokenizer.resolve(),result.returncode)
        if (hashlib.sha256(a.counter.read_bytes()).hexdigest()!=provenance['counter_sha256'] or
                hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()!=provenance['tokenizer_sha256']):
            result_grade['passed']=False
            result_grade['failure']='Counter/tokenizer changed during qualification'
            (output/'qualification.json').write_text(json.dumps(result_grade,indent=2)+'\n')
        (output/'supervisor.json').write_text(json.dumps(dict(passed=result_grade['passed'],exit=result.returncode))+'\n')
        print(json.dumps(result_grade))
        return 0 if result_grade['passed'] else 1
    if a.suite=='reliability':
        from pi_oracles import grade
        qualification=grade(output,node,profile,client_exit=result.returncode)
        passed=result.returncode==0 and qualification['passed']
        (output/'supervisor.json').write_text(json.dumps(dict(passed=passed,exit=result.returncode))+'\n')
        print(json.dumps(dict(passed=passed,report=str(output/'qualification.json'))))
        return 0 if passed else 1
    (output/'supervisor.json').write_text(json.dumps(dict(passed=result.returncode==0,exit=result.returncode))+'\n')
    print(json.dumps(dict(passed=result.returncode==0,report=str(output/'state/run/report.json'))))
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
