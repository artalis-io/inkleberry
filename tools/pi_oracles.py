#!/usr/bin/env python3
"""Independent fixed-task grading. Never imported by the agent process."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from process_tree import run

ORACLES = {
'multi-file-repair': """
import { cents } from './src/money.js';
import { cartTotal } from './src/cart.js';
test('decimal scaling',()=>{for(const [x,y] of [[1.25,125],[0.04,4],[2.99,299],[-1.25,-125]]) assert.equal(cents(x),y);});
test('quantities across items',()=>{assert.equal(cartTotal([{price:1.25,quantity:3},{price:2.99,quantity:2}]),973);assert.equal(cartTotal([{price:4,quantity:0}]),0);});
test('existing errors and empty API',()=>{assert.equal(cartTotal([]),0);assert.throws(()=>cents(NaN),TypeError);assert.throws(()=>cents(Infinity),TypeError);});
""",
'feature-preservation': """
import { cartTotal } from './src/cart.js';
test('legacy behavior preserved',()=>{assert.equal(cartTotal([{price:1.25,quantity:3}]),375);assert.equal(cartTotal([]),0);});
test('percentage applies once after subtotal',()=>{assert.equal(cartTotal([{price:.01,quantity:1},{price:.01,quantity:1}],{discountPercent:50}),1);assert.equal(cartTotal([{price:1.25,quantity:3},{price:2.99,quantity:2}],{discountPercent:12.5}),851);assert.equal(cartTotal([{price:2,quantity:5}],{discountPercent:100}),0);});
test('all invalid percentages rejected even for empty cart',()=>{for(const discountPercent of [-1,101,NaN,Infinity,-Infinity,'10',null]) assert.throws(()=>cartTotal([],{discountPercent}),RangeError);});
""",
'failure-recovery': """
import { multiply } from './src/math.js';
test('signed multiplication',()=>{assert.equal(multiply(7,8),56);assert.equal(multiply(-7,8),-56);assert.equal(multiply(-3,-5),15);});
test('fractions and zero',()=>{assert.equal(multiply(2.5,4),10);assert.equal(multiply(0,13),0);});
""",
'cancel-resume': """
import { cube } from './src/cube.js';
test('positive cubes after reopening',()=>{assert.equal(cube(3),27);assert.equal(cube(10),1000);});
test('negative and fractional cubes',()=>{assert.equal(cube(-4),-64);assert.equal(cube(.5),.125);});
"""
}
PRELUDE="import {test} from 'node:test';\nimport assert from 'node:assert/strict';\n"


def inventory(root, boundary=None):
    boundary=root if boundary is None else boundary
    relative=root.relative_to(boundary)
    cursor=boundary
    for part in (None,*relative.parts):
        if part is not None:cursor=cursor/part
        if cursor.is_symlink() or not cursor.is_dir():
            raise ValueError('workspace root or ancestor is not a plain directory')
    files={}
    pending=[root]
    entries=0
    total=0
    while pending:
        for path in sorted(pending.pop().iterdir()):
            entries+=1
            if entries>128:
                raise ValueError('workspace entry budget exceeded')
            stat=path.lstat()
            if path.is_symlink():
                raise ValueError('workspace symlink')
            if path.is_dir():
                pending.append(path)
            elif path.is_file() and stat.st_nlink==1 and stat.st_size<=65536:
                total+=stat.st_size
                if total>1048576:
                    raise ValueError('workspace byte budget exceeded')
                files[path.relative_to(root).as_posix()]=path.read_bytes()
            else:
                raise ValueError('unsupported workspace entry')
    return files


def validate_diff(spec, files):
    changed=[]
    for name,text in spec['files'].items():
        if name not in files:
            raise ValueError('original file removed: '+name)
        if files[name]!=text.encode():
            if name not in spec['editable']:
                raise ValueError('protected file modified: '+name)
            changed.append(name)
    added=sorted(set(files)-set(spec['files']))
    for name in added:
        if not re.fullmatch(r'(src|test)/[A-Za-z0-9_./-]+\.js',name):
            raise ValueError('unexpected added file: '+name)
    return dict(changed=sorted(changed),added=added,
                sha256={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})


def grade(output, node, profile, run_command=None, client_exit=0):
    """Agent process tree has exited before any private tests are materialized."""
    manifest=json.loads((Path(__file__).parent/'pi/reliability_cases.json').read_text())
    report_path=output/'state/run/report.json'
    client=json.loads(report_path.read_text()) if report_path.exists() else {}
    observed={case['id']:case for case in client.get('cases',[])}
    if len(observed)!=len(client.get('cases',[])):
        raise ValueError('duplicate case reports')
    result=dict(format_version=1,passed=False,client_exit=client_exit,client_exit_report=client.get('client_passed',False),cases=[])
    for spec in manifest['cases']:
        entry=dict(id=spec['id'],passed=False,client_passed=observed.get(spec['id'],{}).get('client_passed',False))
        result['cases'].append(entry)
        try:
            files=inventory(output/'project'/spec['id'],boundary=output)
            entry['diff']=validate_diff(spec,files)
            with tempfile.TemporaryDirectory(prefix='oracle-',dir=output) as folder:
                root=Path(folder)
                for name,data in files.items():
                    if name.startswith('src/') or name in spec['files']:
                        destination=root/name;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)
                test_source=PRELUDE+ORACLES[spec['id']]
                (root/'oracle.test.mjs').write_text(test_source)
                existing=[name for name in spec['files'] if name.startswith('test/')]
                command=['/usr/bin/sandbox-exec','-f',str(profile),str(node),'--test','--test-reporter=tap','oracle.test.mjs',*existing]
                if run_command:
                    child=run_command(command,cwd=root,text=True,capture_output=True,timeout=15)
                    log=child.stdout+child.stderr
                else:
                    log_file=output/'state/run'/f"{spec['id']}-oracle.log"
                    env=dict(PATH=str(node.parent)+':/usr/bin:/bin',HOME=str(output/'home'),TMPDIR=str(output/'tmp'))
                    with log_file.open('w') as stream:
                        child=run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,timeout=15,env=env)
                    log=log_file.read_text()
                (output/'state/run'/f"{spec['id']}-oracle.log").write_text(log)
                expected=ORACLES[spec['id']].count("test('")+sum(text.count("test('") for name,text in spec['files'].items() if name.startswith('test/'))
                entry['oracle_passed']=(child.returncode==0 and re.search(r'^# tests '+str(expected)+r'\s*$',log,re.M) is not None
                    and re.search(r'^# pass '+str(expected)+r'\s*$',log,re.M) is not None
                    and re.search(r'^# fail 0\s*$',log,re.M) is not None)
                entry['expected_tests']=expected
                entry['passed']=entry['oracle_passed'] and entry['client_passed']
                entry['classification']=observed.get(spec['id'],{}).get('classification','not-run')
                if not entry['oracle_passed'] and entry['client_passed']:entry['classification']='independent-test-failure'
                elif entry['passed']:entry['classification']='passed'
        except (OSError,ValueError,subprocess.TimeoutExpired) as error:
            entry['error']=str(error)
            entry['classification']='grading-or-integrity-failure'
    result['passed']=(client_exit==0 and client.get('client_passed') is True and not client.get('infrastructure_error')
        and set(observed)=={s['id'] for s in manifest['cases']} and all(c['passed'] for c in result['cases']))
    (output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
