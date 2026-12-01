#!/usr/bin/env python3
"""Frozen-state RTX head diagnostic; no hybrid autoregressive quality claim."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from compare_boundary_logits import floats, vector_metrics
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_precision import MATRIX, selected
ROOT = Path(__file__).resolve().parents[1]
VOCAB = 200058


def receipt(row, expected):
    if any(type(row.get(k)) is not type(v) or row[k] != v for k, v in expected.items()):
        raise ValueError('Invalid native receipt')


def calibration(captured, replayed):
    if captured != replayed:
        raise ValueError('Own-head replay differs from captured logits')


def summarize(values):
    top = sorted(range(len(values)), key=lambda i: (-values[i], i))[:10]
    return dict(top10_ids=top, top10_logits=[values[i] for i in top],
                int_over_f=values[407]-values[69],
                int_rank=1+sum(v > values[407] for v in values),
                f_rank=1+sum(v > values[69] for v in values))


def campaign(a):
    source = verify(ROOT, a.source_revision, a.source_manifest)
    reference_path = a.reference_root/'report.json'
    old_path = a.precision_root/'report.json'
    reference = json.loads(reference_path.read_text())
    old = json.loads(old_path.read_text())
    if old.get('completed') is not True or old.get('gpu_uuid') != a.gpu:
        raise ValueError('Completed same-device precision report required')
    case = selected(reference)[0]
    identities = {str(p): digest(p) for p in [reference_path, old_path, a.binary,
                  a.model/'model-00001-of-00001.safetensors', a.model/'tokenizer.json']}
    for name in ['model-00001-of-00001.safetensors', 'tokenizer.json']:
        if [h for p,h in reference['hashes'].items() if Path(p).name == name] != [digest(a.model/name)]:
            raise ValueError('Model identity mismatch')
    prompt = a.output/'prompt.i32'
    prompt.write_bytes(struct.pack('<'+'i'*len(case['prompt']), *case['prompt']))
    identities[str(prompt)] = digest(prompt)
    report = dict(completed=False, source=source, gpu_uuid=a.gpu, artifacts=identities,
                  prompt_sha256=case['prompt_sha256'], states=[], rows=[],
                  graphs=True, mtp=False, context_tokens=65536,
                  note='One boundary only; exact upstream retains mixed expert precision.')
    def invoke(args, directory):
        log = directory/'run.log'
        command = [sys.executable, str(ROOT/'tools/run_cuda_smoke.py'),
                   '/usr/local/cuda/lib64', str(a.binary), str(a.model)] + args
        with log.open('x') as out:
            result = run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES='',
                         INKLEBERRY_TEST_GPU_UUID=a.gpu,
                         INKLEBERRY_TEST_TIMEOUT_SECONDS='1200'), timeout=1230,
                         stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError('Native diagnostic failed: '+str(log))
        return [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
    try:
        for i, (weight, kv, mode, fmt) in enumerate(MATRIX):
            directory = a.output/f'state-{i}'; directory.mkdir()
            rows = invoke([weight, 'capture', str(prompt), str(directory), kv], directory)
            if len(rows) != 1:
                raise ValueError('Missing capture receipt')
            row = rows[0]
            receipt(row, dict(kind='head-state', mode=mode, kv=fmt,
                    prompt_tokens=len(case['prompt']), width=(len(case['prompt'])-1)%8+1,
                    repetitions=2))
            prior = [r for r in old['rows'] if (r['weight'],r['kv'],r['case']) == (weight,kv,'code')]
            if len(prior) != 1 or row['selected'] != prior[0]['native']['tokens'][0]:
                raise ValueError('First token changed from full generation')
            if type(row['position']) is not int or not 0 <= row['position'] < 65536:
                raise ValueError('Invalid capture position')
            if report['states'] and row['position'] != report['states'][0]['receipt']['position']:
                raise ValueError('Upstream states are not at the same position')
            logits = floats(directory/'own.logits.f32', VOCAB)
            if logits[row['selected']] != max(logits):
                raise ValueError('Capture argmax mismatch')
            floats(directory/'norm.f32',row['width']*2304)
            if struct.unpack('<i',(directory/'position.i32').read_bytes()) != (row['position'],):
                raise ValueError('Position receipt mismatch')
            if mode == 2:
                for name, oldname in [('norm.f32','case-0.norm.f32'),('own.logits.f32','case-0.logits.f32')]:
                    if digest(directory/name) != digest(a.precision_root/(weight+'-'+kv)/oldname):
                        raise ValueError('Frozen baseline capture changed')
            state = dict(index=i, weight=weight, kv=kv, receipt=row,
                         hashes={n:digest(directory/n) for n in ['norm.f32','position.i32','own.logits.f32']})
            report['states'].append(state)
            print(json.dumps(state), flush=True)
        hf = floats(a.reference_root/'first-code-8192-0.f32', VOCAB)
        for weight, mode in [('nvfp4',2),('fp8',1),('exact',0)]:
            directory = a.output/('head-'+weight); directory.mkdir()
            rows = invoke([weight,'replay',str(a.output),str(directory)], directory)
            if len(rows) != 4:
                raise ValueError('Incomplete replay')
            for i, row in enumerate(rows):
                state = report['states'][i]
                receipt(row, dict(kind='head-replay',head_mode=mode,state=i,
                        width=state['receipt']['width'],position=state['receipt']['position'],repetitions=2))
                path = directory/f'state-{i}.logits.f32'
                values = floats(path,VOCAB)
                own_path = a.output/f'state-{i}'/'own.logits.f32'
                if weight == state['weight']:
                    calibration(own_path.read_bytes(),path.read_bytes())
                result = dict(state=i,upstream=state['weight']+'/'+state['kv'],head=weight,
                    logits_sha256=digest(path),**summarize(values),
                    versus_own=vector_metrics(floats(own_path,VOCAB),values),
                    versus_hf=vector_metrics(hf,values))
                report['rows'].append(result); print(json.dumps(result),flush=True)
        for state in report['states']:
            for name, sha in state['hashes'].items():
                if digest(a.output/f"state-{state['index']}"/name) != sha:
                    raise ValueError('Frozen state changed')
        for path, sha in identities.items():
            if digest(Path(path)) != sha:
                raise ValueError('Input changed')
        if verify(ROOT,a.source_revision,a.source_manifest) != source:
            raise ValueError('Source changed')
        report['completed'] = True
    except BaseException as e:
        report['failure'] = str(e)
        raise
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['binary','reference-root','precision-root','model','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path)
    a = p.parse_args()
    if sys.platform != 'linux': p.error('Native Linux required')
    for name in ['binary','reference_root','precision_root','model']:
        setattr(a,name,getattr(a,name).resolve(strict=True))
    a.output = a.output.resolve(); a.output.mkdir(parents=True,exist_ok=False)
    campaign(a)
if __name__ == '__main__': main()
