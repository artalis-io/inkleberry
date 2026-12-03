#!/usr/bin/env python3
"""Frozen 8K first-Q/R/G/S replacement; controls keep production numerics intact."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from benchmark_phases import quality
from compare_phase_reference import code_check, ids_hash
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_precision import selected, validate, boundary

ROOT=Path(__file__).resolve().parents[1]
MODES=(('baseline','nvfp4','none',2),('exact','exact','none',0),
       ('nvfp4-replay','nvfp4','nvfp4-replay',2),('qrgs-bf16','nvfp4','bf16',2))


def intervention(row,mode,source_hash):
    if (row.get('kind')!='projection-intervention' or row.get('mode')!=mode
        or row.get('source_sha256')!=(source_hash if mode!='none' else '')
        or row.get('model_descriptors_unchanged') is not True or row.get('input')!='existing-fp16'):
        raise ValueError('Invalid intervention identity')
    for key in ('prefill_hook_calls','forward_hook_calls'):
        value=row.get(key)
        if type(value) is not int or (value!=0 if mode=='none' else not 0<value<=100000):
            raise ValueError('Invalid hook coverage')


def control(row,case,prior,weight):
    matches=[r for r in prior['rows'] if (r['weight'],r['kv'],r['case'])==(weight,'fp8',case['kind'])]
    if (len(matches)!=1 or row['tokens']!=matches[0]['native']['tokens']
        or row['finish']!=matches[0]['native']['finish']):
        raise ValueError('Frozen precision control did not reproduce')


def reference_device(release,prior,target,origin=None):
    origin=origin or target
    if (release.get('gpu_uuid')!=origin or release.get('completed') is not True
        or prior.get('completed') is not True or prior.get('gpu_uuid')!=origin):
        raise ValueError('Completed matching reference/controls required')
    return origin


def campaign(a):
    source=verify(ROOT,a.source_revision,a.source_manifest)
    files=[a.binary,a.operands,a.controls,a.reference_root/'report.json',
           a.reference_root.parent/'device-release.json',a.model/'tokenizer.json',
           a.model/'model-00001-of-00001.safetensors',ROOT/'docs/validation/rtx-quantization-diagnosis-2026-12-01.json',
           ROOT/'docs/validation/rtx-precision-controls-2026-12-01.json']
    identities={str(p):digest(p) for p in files}
    audit=json.loads(files[-2].read_text())
    frozen=json.loads(files[-1].read_text())
    if digest(a.controls)!=frozen['raw_report_sha256']:
        raise ValueError('Frozen precision-control report identity mismatch')
    if (a.operands.stat().st_size!=6552*2304*2 or digest(a.operands)!=audit['inputs']['bf16']['sha256']
        or not audit['original_checkpoint']['capture_matches']):
        raise ValueError('Audited original BF16 operands required')
    reference=json.loads((a.reference_root/'report.json').read_text());cases=selected(reference)
    release=json.loads((a.reference_root.parent/'device-release.json').read_text())
    prior=json.loads(a.controls.read_text())
    origin=reference_device(release,prior,a.gpu,a.reference_gpu)
    if prior.get('reference_report_sha256')!=digest(a.reference_root/'report.json'):
        raise ValueError('Completed matching reference/controls required')
    for name in ['model-00001-of-00001.safetensors','tokenizer.json']:
        if [h for p,h in reference['hashes'].items() if Path(p).name==name]!=[identities[str(a.model/name)]]:
            raise ValueError('Model identity mismatch')
    input_path=a.output/'input.txt'
    input_path.write_text(''.join(f"{c['which']} {len(c['prompt'])} {len(c['reference']['tokens'])}\n"+
                         ' '.join(map(str,c['prompt']))+'\n'+' '.join(map(str,c['reference']['tokens']))+'\n' for c in cases))
    identities[str(input_path)]=digest(input_path)
    report=dict(completed=False,source=source,gpu_uuid=a.gpu,reference_gpu_uuid=origin,
                cross_gpu_reference=origin!=a.gpu,artifacts=identities,
                graphs=True,mtp=False,context_tokens=65536,maximum_new_tokens=1536,rows=[])
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from transformers import PreTrainedTokenizerFast
    tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(a.model/'tokenizer.json'))
    try:
        for name,weight,mode,weight_id in MODES:
            directory=a.output/name;directory.mkdir();log=directory/'run.log'
            command=[sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),'/usr/local/cuda/lib64',str(a.binary),
                     str(a.model),str(input_path),str(directory),weight,'fp8',mode,str(a.operands)]
            with log.open('x') as out:
                status=run(command,env=dict(os.environ,INKLEBERRY_TEST_GPU_UUID=a.gpu,
                           INKLEBERRY_TEST_TIMEOUT_SECONDS='1200'),timeout=1230,stdout=out,stderr=subprocess.STDOUT)
            if status.returncode:raise ValueError('Native intervention failed: '+name)
            records=[json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
            rows=[r for r in records if r.get('kind')=='precision-result']
            hooks=[r for r in records if r.get('kind')=='projection-intervention']
            if len(records)!=3 or len(rows)!=2 or [r['case'] for r in rows]!=[0,1] or len(hooks)!=1:
                raise ValueError('Incomplete intervention receipt')
            intervention(hooks[0],mode,identities[str(a.operands)])
            for row,case in zip(rows,cases):
                validate(row,case,weight_id,1)
                if mode=='none':control(row,case,prior,weight)
                text=tokenizer.decode(row['tokens'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                checks=quality(case['kind'],text)
                checks.update(eos=row['finish']==1,utf8='\ufffd' not in text,
                              no_unexpected_channels=not any(i in (200008,200024,200049) for i in row['tokens']))
                if case['kind']=='code':checks.update(code_check(text,directory/'compile'))
                comparisons={r['mode']:dict(identical=row['tokens']==r['native']['tokens'],
                    shared_prefix_tokens=next((i for i,(x,y) in enumerate(zip(row['tokens'],r['native']['tokens'])) if x!=y),
                                              min(len(row['tokens']),len(r['native']['tokens']))))
                             for r in report['rows'] if r['case']==case['kind']}
                report['rows'].append(dict(mode=name,case=case['kind'],native=row,hook=hooks[0],text=text,
                                          checks=checks,boundary=boundary(row,case,directory,a.reference_root),
                                          comparisons=comparisons))
                print(json.dumps(dict(mode=name,case=case['kind'],checks=checks,first_divergence=row['first_divergence'])),flush=True)
        if any(digest(Path(p))!=h for p,h in identities.items()) or verify(ROOT,a.source_revision,a.source_manifest)!=source:
            raise ValueError('Source/artifact changed')
        report['completed']=True
    except BaseException as error:report['failure']=str(error);raise
    finally:(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['binary','operands','controls','model','reference-root','output']:
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--gpu',required=True);p.add_argument('--reference-gpu',help='Explicit original reference GPU; frozen control outputs must still reproduce')
    p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path);a=p.parse_args()
    if sys.platform!='linux':p.error('Native Linux required')
    for name in ['binary','operands','controls','model','reference_root']:
        setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    campaign(a)


if __name__=='__main__':main()
