#!/usr/bin/env python3
"""Explicit Docker preflight with non-model fixtures; no GPU or reserve use."""
import argparse
import subprocess
from sandbox import run_code


def check(image):
    def containers():return set(subprocess.check_output(['docker','ps','-aq','--filter','ancestor='+image],text=True,timeout=30).split())
    before=containers()
    python=dict(language='python',inputs=[[],[1,2],[-3,0,4]])
    result=run_code('def solve(values):\n    return sum(values)',python,image)
    assert [x['value'] for x in result]==[0,3,1] and all(x['mutated'] is False for x in result)
    c=dict(language='c',inputs=[[],[1,2],[-3,0,4]])
    for repeat in range(10):
        result=run_code('#include <stddef.h>\nint solve(const int *a, size_t n) { int v=0; for(size_t i=0;i<n;i++)v+=a[i]; return v; }',c,image)
        assert [x['value'] for x in result]==[0,3,1] and all(x['mutated'] is False for x in result)
    for code,task,timeout in [
        ('def solve(a):\n    while True: pass',python,1),
        ('def solve(a):\n    open("/work/candidate.py","w").write("bad")\n    return 0',python,5),
        ('#include <stddef.h>\nint solve(const int*a,size_t n){return a[64+n];}',c,10)]:
        try:run_code(code,task,image,timeout=timeout)
        except ValueError:pass
        else:raise AssertionError('Unsafe or unbounded code was not rejected')
    assert containers()==before,'Owned sandbox containers remain after preflight'
    print('Docker preflight: Python/C correct outputs (10 C repetitions), timeout, read-only write rejection, ASan bounds and cleanup pass')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',required=True)
    a=p.parse_args();check(a.image)
