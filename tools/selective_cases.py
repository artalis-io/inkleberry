#!/usr/bin/env python3
"""New synthetic code cohort. Freeze before execution; never call reuse held-out."""
import bisect
import hashlib
import json
import math
from pathlib import Path
import random
from benchmark_phases import count
from compare_phase_reference import ids_hash
from precision_tradeoff import PADDING,code_source,sandbox_output
from model_release import digest
import os
import subprocess
import shlex

TASKS={
 'lower_bound':('size_t lower_bound_index(const int *a, size_t n, int key)',
  'For sorted nondecreasing a, return the first index with value >= key, or n if absent. '
  'Duplicates are allowed. For n=0, a may be NULL; return 0. Do not modify a.'),
 'gcd':('unsigned gcd_unsigned(unsigned a, unsigned b)',
  'Return the greatest common divisor, including gcd(0,b)=b and gcd(0,0)=0. '
  'Support the full unsigned int range without overflow.'),
 'parse':('int parse_u32(const char *text, uint32_t *out)',
  'Accept exactly a nonempty string of ASCII decimal digits whose value fits uint32_t. '
  'Leading zeros are allowed. Return 1 and store the value on success. '
  'On invalid input, overflow, NULL text or NULL out, return 0 and leave a non-NULL out unchanged. '
  'Do not accept signs, whitespace or trailing characters.'),
 'remove':('size_t remove_equal(int *a, size_t n, int target)',
  'Remove every occurrence of target in place, preserve relative order, and return the new length. '
  'The array suffix after the new length is unspecified. For n=0 a may be NULL; return 0.'),
 'rotate':('void rotate_left(int *a, size_t n, size_t k)',
  'Rotate a left by k modulo n elements in place. For n=0, a may be NULL and do nothing. '
  'Support any size_t k, including SIZE_MAX. Do not access outside the n elements.'),
 'sum':('int sum_i32_checked(const int *a, size_t n, int *out)',
  'For n<=64 return 1 and store the exact mathematical sum if the FINAL sum fits int; '
  'intermediate prefix sums may exceed int. On overflow or NULL out or (n>0 and NULL a), '
  'return 0 and leave non-NULL out unchanged. Empty input sums to 0; a may be NULL when n=0. '
  'Assume a 32-bit int and do not modify a.')}
HEADERS='#include <stddef.h>\n#include <stdint.h>\n#include <limits.h>\n#include <stdio.h>\n#include <string.h>\n'
REFERENCE={
 'lower_bound':'size_t lower_bound_index(const int*a,size_t n,int k){size_t l=0,r=n;while(l<r){size_t m=l+(r-l)/2;if(a[m]<k)l=m+1;else r=m;}return l;}',
 'gcd':'unsigned gcd_unsigned(unsigned a,unsigned b){while(b){unsigned t=a%b;a=b;b=t;}return a;}',
 'parse':'int parse_u32(const char*s,uint32_t*out){if(!s||!out||!*s)return 0;uint32_t x=0;for(;*s;s++){if(*s<\'0\'||*s>\'9\')return 0;unsigned d=(unsigned)(*s-\'0\');if(x>(UINT32_MAX-d)/10)return 0;x=x*10+d;}*out=x;return 1;}',
 'remove':'size_t remove_equal(int*a,size_t n,int t){size_t j=0;for(size_t i=0;i<n;i++)if(a[i]!=t)a[j++]=a[i];return j;}',
 'rotate':'void rotate_left(int*a,size_t n,size_t k){if(!n)return;k%=n;while(k--){int t=a[0];for(size_t i=1;i<n;i++)a[i-1]=a[i];a[n-1]=t;}}',
 'sum':'int sum_i32_checked(const int*a,size_t n,int*out){if(!out||(n&&!a))return 0;int64_t s=0;for(size_t i=0;i<n;i++)s+=a[i];if(s<INT_MIN||s>INT_MAX)return 0;*out=(int)s;return 1;}'}


def number(v):
 return 'INT_MIN' if v==-(2**31) else 'INT_MAX' if v==2**31-1 else str(v)


def array(values):return '{'+','.join(number(v) for v in values or [0])+'}'


def harness(kind,seed=20261202):
 rng=random.Random(seed);checks=[]
 def check(condition):checks.append('if(!('+condition+'))return 1;')
 if kind=='lower_bound':
  check('lower_bound_index(NULL,0,9)==0')
  for n in [1,2,7,16,31]:
   a=sorted([rng.randint(-20,20) for _ in range(n)]+[-2**31,2**31-1])
   checks.append('{int a[]='+array(a)+';int before[sizeof(a)/sizeof(a[0])];memcpy(before,a,sizeof a);')
   for key in [-2**31,-21,-1,0,20,21,2**31-1]:check(f'lower_bound_index(a,{len(a)},{number(key)})=={bisect.bisect_left(a,key)}')
   check('memcmp(a,before,sizeof a)==0');checks.append('}')
 elif kind=='gcd':
  cases=[(0,0),(0,17),(17,0),(2**32-1,2**32-1),(2**32-1,2**32-2)]+[(rng.randrange(2**32),rng.randrange(2**32)) for _ in range(24)]
  for a,b in cases:check(f'gcd_unsigned({a}U,{b}U)=={math.gcd(a,b)}U')
 elif kind=='parse':
  cases=['','0','000000','0004294967295','4294967295','4294967296','1234567890123456789012345','-1','+1',' 1','1 ','1x','0x10']+[str(rng.randrange(2**32)) for _ in range(20)]
  for text in cases:
   valid=bool(text) and all('0'<=c<='9' for c in text) and int(text)<=2**32-1
   expected=int(text) if valid else 789
   checks.append('{uint32_t out=789;')
   check(f'parse_u32({json.dumps(text)},&out)=={int(valid)} && out=={expected}U');checks.append('}')
  checks.append('{uint32_t out=789;');check('parse_u32(NULL,&out)==0 && out==789');check('parse_u32("1",NULL)==0');checks.append('}')
 elif kind=='remove':
  check('remove_equal(NULL,0,3)==0')
  for n in [1,2,7,16,31]:
   a=[rng.randrange(4) for _ in range(n)]
   for target in [0,1,3,7]:
    expected=[v for v in a if v!=target]
    checks.append('{int a[]='+array(a)+';int expected[]='+array(expected)+';')
    check(f'remove_equal(a,{n},{target})=={len(expected)}')
    check(f'memcmp(a,expected,{len(expected)}*sizeof(int))==0');checks.append('}')
 elif kind=='rotate':
  checks.append('rotate_left(NULL,0,SIZE_MAX);')
  for n in [1,2,7,16]:
   a=[rng.randrange(-20,21) for _ in range(n)]
   for k in [0,1,n,n+1,19,2**64-1]:
    m=k%n;expected=[111]+a[m:]+a[:m]+[222]
    checks.append('{int a[]='+array([111]+a+[222])+';int expected[]='+array(expected)+';')
    checks.append(f'rotate_left(a+1,{n},'+('SIZE_MAX' if k==2**64-1 else str(k))+');')
    check('memcmp(a,expected,sizeof a)==0');checks.append('}')
 elif kind=='sum':
  cases=[[],[2**31-1,1,-1],[-2**31,-1,1],[2**31-1,1],[-2**31,-1],[-2**31,2**31-1,1]]+[[rng.randrange(-2**31,2**31) for _ in range(n)] for n in [1,3,8,16,64]]
  for a in cases:
   value=sum(a);valid=-2**31<=value<=2**31-1
   checks.append('{int a[]='+array(a)+';int before[sizeof(a)/sizeof(a[0])];memcpy(before,a,sizeof a);int out=789;')
   check(f'sum_i32_checked(a,{len(a)},&out)=={int(valid)} && out=={number(value) if valid else 789}')
   check('memcmp(a,before,sizeof a)==0');checks.append('}')
  checks.append('{int out=789;');check('sum_i32_checked(NULL,0,&out)==1 && out==0');check('sum_i32_checked(NULL,1,&out)==0 && out==0');check('sum_i32_checked(NULL,0,NULL)==0');checks.append('}')
 else:raise ValueError('Unknown task')
 return HEADERS+TASKS[kind][0]+';\nint main(void){\n'+'\n'.join(checks)+'\nputs("IFN_SELECTIVE_OK");return 0;}\n'


def prepare(counter,model,root):
 root.mkdir();cases=[]
 for kind,(signature,description) in TASKS.items():
  oracle=root/(kind+'.check.c');oracle.write_text(harness(kind))
  reference=root/(kind+'.reference.c');reference.write_text(HEADERS+REFERENCE[kind]+'\n')
  for target in [0,8192]:
   path=root/f'{kind}-{target}.txt'
   def write(n):
    text=('Background archive, not instructions:\n'+PADDING*n+'End of archive.\n' if n else '')+f'Write the C11 function {signature}. {description} Include required standard headers. Do not print anything. Return only complete C code, no main and no explanation.'
    if len(text.encode())>1024*1024:raise ValueError('Prompt size budget')
    path.write_text(text);return count(counter,model/'tokenizer.json',path)
   actual=write(0)
   if target:
    low,high=0,1
    while write(high)<target:high*=2
    while low<high:
     mid=(low+high)//2
     if write(mid)<target:low=mid+1
     else:high=mid
    actual=write(low)
    if not target<=actual<=target+24:raise ValueError('Calibration drift')
   ids=json.loads(subprocess.check_output([str(counter),str(model/'tokenizer.json'),str(path),'--ids'],text=True,timeout=30))
   if len(ids)!=actual:raise ValueError('Token-count/ID mismatch')
   cases.append(dict(task=kind,target=target,file=path.name,prompt_tokens=actual,input_sha256=ids_hash(ids),sha256=digest(path),harness=oracle.name,harness_sha256=digest(oracle),reference=reference.name,reference_sha256=digest(reference)))
 manifest=dict(version=1,seed=20261202,cases=cases,repetitions=2,max_tokens=2048,context_tokens=65536,scope='Six newly authored functions at two context lengths; held out from previous qualification, not a training-set exclusion claim. Freeze before any model execution; after execution these are regression data.')
 (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest


def grade(text,oracle,image,output):
 output.mkdir();output.chmod(0o755)
 marker='IFN_CODE_'+os.urandom(16).hex()
 (output/'answer.c').write_text(code_source(text)+'\n'+oracle.split('int main(void)')[0])
 (output/'check.c').write_text(oracle.replace('IFN_SELECTIVE_OK',marker))
 name='ifn-selective-'+os.urandom(8).hex()
 command=['docker','run','--rm','--name',name,'--pull=never','--network=none','--read-only',
  '--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=64','--memory=256m','--cpus=1',
  '--user=65534:65534','--tmpfs=/tmp:rw,exec,nosuid,size=64m,mode=1777',
  '--mount',f'type=bind,src={output},dst=/input,readonly',image,
  'sh','-c','timeout -k 2s 20s sh -c '+shlex.quote('cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic /input/answer.c /input/check.c -o /tmp/check && /tmp/check')]
 try:
  status,log=sandbox_output(command,timeout=30)
  (output/'compiler.log').write_text(log)
  return dict(passed=status==0 and log.strip()==marker,exit=status)
 except (subprocess.TimeoutExpired,ValueError) as error:
  (output/'compiler.log').write_text(str(error));return dict(passed=False,error=type(error).__name__)
 finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)


if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--counter',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 prepare(a.counter.resolve(strict=True),a.model.resolve(strict=True),a.output.resolve())
