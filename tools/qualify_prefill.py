#!/usr/bin/env python3
"""Public-ABI prefill cancellation proof; explicit idle GPU, owned process group."""
import argparse
import json
import os
from pathlib import Path
import sys
from model_release import FILES, digest
from process_tree import run
from qualification_source import verify

ROOT=Path(__file__).resolve().parents[1]


def validate(records):
    cursor=0
    cases=[]
    for profile in range(3):
        baseline=records[cursor];cursor+=1
        if baseline.get('kind')!='baseline' or baseline.get('profile')!=profile:
            raise ValueError('Missing ordered profile baseline')
        output=baseline.get('output')
        if not isinstance(output,list) or not 0<len(output)<=64 or any(type(t) is not int or not 0<=t<200058 for t in output):
            raise ValueError('Invalid baseline output')
        for repetition in range(3):
            proof,recovery=records[cursor:cursor+2];cursor+=2
            if (proof.get('kind')!='prefill' or proof.get('profile')!=profile or proof.get('repetition')!=repetition
                or proof.get('passed') is not True or proof.get('generated')!=0):
                raise ValueError('Missing/failed cancellation')
            observed,processed,total,latency=[proof[k] for k in ['observed','processed','input_tokens','cancel_ns']]
            if any(type(n) is not int for n in [observed,processed,total,latency]) or not 2048<=observed<=processed<total or not 0<latency<5000000000:
                raise ValueError('Cancellation does not prove a partial completed prefill')
            if (recovery.get('kind')!='recovery' or recovery.get('profile')!=profile or recovery.get('repetition')!=repetition
                or recovery.get('passed') is not True or recovery.get('output')!=output):
                raise ValueError('Recovery diverged from the same-profile clean baseline')
            cases.append(proof)
    if records[cursor:]!=[dict(kind='end',passed=True)]:
        raise ValueError('Missing or extra terminal history')
    return dict(passed=True,profiles=['ar','fixed','adaptive'],cases=cases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['executable','provider','model','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--library-path',required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path)
    a=p.parse_args()
    if sys.platform!='linux':p.error('Native qualifier requires Linux')
    source=verify(ROOT,a.source_revision,a.source_manifest)
    for name in ['executable','provider','model']:
        setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output.mkdir(parents=True,exist_ok=False)
    identities={str(path):digest(path) for path in [a.executable,a.provider,*[a.model/name for name in FILES]]}
    command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),a.library_path,str(a.executable),str(a.model)]
    manifest=dict(source=source,artifacts=identities,command=command,gpu=a.gpu,timeout_seconds=600)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(passed=False)
    try:
        with (a.output/'history.jsonl').open('x') as log,(a.output/'stderr.log').open('x') as err:
            result=run(command,stdout=log,stderr=err,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,
                       INKLEBERRY_TEST_TIMEOUT_SECONDS='600',INKLEBERRY_TEST_GUARD_STDERR='1'),timeout=630)
        if result.returncode:raise ValueError('Owned worker failed: '+str(result.returncode))
        records=[json.loads(line) for line in (a.output/'history.jsonl').read_text().splitlines()]
        report=validate(records)
        if verify(ROOT,a.source_revision,a.source_manifest)!=source:
            raise ValueError("Qualification source changed")
        for path,identity in identities.items():
            if digest(Path(path))!=identity:raise ValueError('Qualification input changed')
    except BaseException as error:
        report=dict(passed=False,failure=str(error))
        raise
    finally:
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
