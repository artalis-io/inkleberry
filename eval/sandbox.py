"""Disposable CPU-only code checks. Only actual test inputs are mounted, never answers."""
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parent
LIMIT=1024*1024


def bounded(command,timeout=20):
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    data=bytearray();deadline=time.monotonic()+timeout
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout,selectors.EVENT_READ)
            while selector.get_map():
                if time.monotonic()>deadline:raise ValueError('Sandbox timeout')
                for key,events in selector.select(min(0.2,max(0,deadline-time.monotonic()))):
                    block=os.read(key.fileobj.fileno(),8192)
                    if not block:selector.unregister(key.fileobj);continue
                    data.extend(block)
                    if len(data)>LIMIT:raise ValueError('Sandbox output limit exceeded; tail='+repr(bytes(data[-400:])))
        process.wait(timeout=max(0.1,deadline-time.monotonic()))
        return process.returncode,data.decode('utf-8','strict')
    finally:
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()
        process.stdout.close()


def code_only(text,language):
    text=text.strip()
    if not text.startswith('```'):return text
    lines=text.splitlines()
    allowed=('', 'c') if language=='c' else ('','python','py')
    if len(lines)<3 or lines[0][3:].strip().lower() not in allowed or lines[-1]!='```':
        raise ValueError('Malformed code fence')
    return '\n'.join(lines[1:-1])


def run_code(text,task,image,timeout=20):
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):raise ValueError('Use immutable local sandbox image ID')
    if task['language'] not in ('c','python'):raise ValueError('Unsupported language')
    with tempfile.TemporaryDirectory(prefix='ifn-eval-code-') as directory:
        work=Path(directory);work.chmod(0o755)
        code=code_only(text,task['language'])
        if len(code.encode())>65536:raise ValueError('Code output too large')
        if task['language']=='python':
            (work/'candidate.py').write_text(code)
            (work/'inputs.json').write_text(json.dumps(task['inputs']))
            (work/'driver.py').write_bytes((ROOT/'sandbox/python_driver.py').read_bytes())
            command=['python3','-I','/work/driver.py']
        else:
            (work/'candidate.c').write_text(code)
            (work/'driver.c').write_bytes((ROOT/'sandbox/c_driver.c').read_bytes())
            (work/'inputs.txt').write_text(str(len(task['inputs']))+'\n'+'\n'.join(str(len(a))+' '+' '.join(map(str,a)) for a in task['inputs'])+'\n')
            command=['sh','-c','gcc -std=c11 -O1 -fno-pie -no-pie -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer /work/candidate.c /work/driver.c -lm -o /tmp/check && /tmp/check < /work/inputs.txt']
        for path in work.iterdir():path.chmod(0o444)
        arguments=['docker','create','-e','NVIDIA_VISIBLE_DEVICES=void','--network','none','--read-only','--cap-drop','ALL',
                   '--security-opt','no-new-privileges','--user','65534:65534','--pids-limit','64',
                   '--label','io.artalis.inkleberry.eval=true','--memory','256m','--cpus','1','--ulimit','nofile=64:64','--ulimit','fsize=1048576:1048576',
                   '--tmpfs','/tmp:rw,nosuid,nodev,exec,size=32m,mode=1777',
                   '--mount',f'type=bind,src={work},dst=/work,readonly',image,'timeout','--signal=KILL',str(timeout)+'s',*command]
        created=subprocess.run(arguments,capture_output=True,text=True,timeout=30,check=True).stdout.strip()
        if not re.fullmatch('[0-9a-f]{64}',created):raise ValueError('Invalid owned container ID')
        try:
            status,output=bounded(['docker','start','-a',created],timeout=timeout)
            if status:raise ValueError('Code compile/runtime error: '+output[-1000:])
        finally:
            previous={s:signal.signal(s,signal.SIG_IGN) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP)}
            try:subprocess.run(['docker','rm','-f',created],capture_output=True,timeout=30,check=True)
            finally:
                for s,handler in previous.items():signal.signal(s,handler)
        if task['language']=='python':
            result=json.loads(output)
        else:
            pairs=[line.split() for line in output.splitlines()]
            if any(len(p)!=2 or p[1] not in ('0','1') for p in pairs):raise ValueError('Unexpected C output')
            result=[dict(value=int(p[0]),mutated=p[1]=='1') for p in pairs]
        if not isinstance(result,list) or len(result)!=len(task['inputs']):raise ValueError('Missing code-test outputs')
        return result
