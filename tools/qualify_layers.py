#!/usr/bin/env python3
"""Sparse aligned RTX layer states; descriptive differences, no numerical acceptance threshold."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from compare_numerics import STAGES, floats
from compare_phase_reference import ids_hash
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_head_replay import receipt
from qualify_precision import MATRIX
from projection_reference import analyse, decomposition, controls
ROOT = Path(__file__).resolve().parents[1]
LAYER_STAGES = {k:(8 if k == 'router_ids' else STAGES[k]) for k in (
    'embedding','attention_input','qrgs','key_projection','attention_output_projection',
    'router_logits','router_weights','router_ids','moe_output','final_norm')}


def expected(count):
    if type(count) is not int or not 32 < count <= 16384:
        raise ValueError('Invalid prompt count')
    prefill = (count-1)//8*8
    positions = [0]+list(range(2047,prefill,2048))+[count-1]
    result = {}
    for pos in positions:
        for stage,width in LAYER_STAGES.items():
            if stage == 'moe_output' and pos < prefill: continue
            visits = [0] if stage == 'embedding' else [48] if stage == 'final_norm' else range(48)
            batch = min(2048,prefill-pos//2048*2048) if pos < prefill else count-prefill
            for visit in visits:
                result[pos,visit,stage] = (width,'i32' if stage == 'router_ids' else 'f32',batch)
    return result


def prompt_identity(data, sha):
    if not data or len(data)%4:
        raise ValueError('Invalid prompt bytes')
    count = len(data)//4; expected(count)
    if ids_hash(struct.unpack('<'+'i'*count,data)) != sha:
        raise ValueError('Prompt differs from audited head experiment')
    return count


def load(directory, count, run=1):
    coverage = expected(count)
    index = [json.loads(line) for line in (directory/f'trace-{run}.jsonl').read_text().splitlines()]
    result = {}; offset = 0
    with (directory/f'trace-{run}.bin').open('rb') as data:
        for row in index:
            if any(type(row.get(k)) is not int for k in ['position','visit','width','batch','offset']):
                raise ValueError('Invalid trace counter')
            key = row['position'],row['visit'],row['stage']
            if key not in coverage or key in result or (row['width'],row['dtype'],row['batch']) != coverage[key] or row['offset'] != offset:
                raise ValueError('Unexpected, duplicate or misaligned trace')
            payload = data.read(row['width']*4)
            if len(payload) != row['width']*4:
                raise ValueError('Truncated tensor')
            if row['dtype'] == 'f32':
                floats(payload)
            else:
                ids = struct.unpack('<8i',payload)
                if len(set(ids)) != 8 or any(not 0 <= i < 128 for i in ids):
                    raise ValueError('Invalid expert choices')
            result[key] = payload; offset += len(payload)
        if data.read(1) or result.keys() != coverage.keys():
            raise ValueError('Incomplete trace coverage or trailing payload')
    return result


def metrics(left, right):
    if len(left) != len(right) or not left:
        raise ValueError('Unaligned vectors')
    x,y = floats(left),floats(right)
    delta = [a-b for a,b in zip(x,y)]
    xx,yy = sum(a*a for a in x),sum(b*b for b in y)
    rms = math.sqrt(sum(d*d for d in delta)/len(delta))
    return dict(max_abs=max(abs(d) for d in delta),rms=rms,
                right_rms=math.sqrt(yy/len(y)),
                relative_l2=math.sqrt(sum(d*d for d in delta)/yy) if yy else None,
                cosine=sum(a*b for a,b in zip(x,y))/math.sqrt(xx*yy) if xx and yy else (1 if left == right else None),
                different_values=sum(a!=b for a,b in zip(x,y)))


def compare(left,right):
    if left.keys() != right.keys(): raise ValueError('Trace coverage mismatch')
    order = {stage:i for i,stage in enumerate(LAYER_STAGES)}
    rows = []
    for key in sorted(left,key=lambda k:(k[0]//2048,k[1],order[k[2]],k[0])):
        a,b = left[key],right[key]
        row = dict(position=key[0],visit=key[1],stage=key[2],byte_identical=a==b)
        if key[2] == 'router_ids':
            x,y = struct.unpack('<8i',a),struct.unpack('<8i',b)
            row.update(left_ids=x,right_ids=y,shared_experts=len(set(x)&set(y)),same_order=x==y)
        else: row.update(metrics(a,b))
        rows.append(row)
    return dict(compared_tensors=len(rows),different_tensors=sum(not r['byte_identical'] for r in rows),
                first_difference=next((r for r in rows if not r['byte_identical']),None),rows=rows)


def campaign(a):
    source = verify(ROOT,a.source_revision,a.source_manifest)
    prior_path = a.head_root/'report.json'; prior = json.loads(prior_path.read_text())
    if prior.get('completed') is not True or prior.get('gpu_uuid') != a.gpu:
        raise ValueError('Completed same-device head experiment required')
    identities = {str(p):digest(p) for p in [prior_path,a.binary,a.head_root/'prompt.i32',
                  a.model/'model-00001-of-00001.safetensors',a.model/'tokenizer.json']}
    for name in ['model-00001-of-00001.safetensors','tokenizer.json']:
        if [h for p,h in prior['artifacts'].items() if Path(p).name == name] != [digest(a.model/name)]:
            raise ValueError('Model identity mismatch')
    projection_prior = None
    if a.projection:
        previous_path = a.projection/'report.json'
        projection_prior = json.loads(previous_path.read_text())
        if projection_prior.get('completed') is not True or projection_prior.get('gpu_uuid') != a.gpu:
            raise ValueError('Completed same-device layer trace required')
        identities[str(previous_path)] = digest(previous_path)
        for name in ['model-00001-of-00001.safetensors','tokenizer.json']:
            if [h for p,h in projection_prior['artifacts'].items() if Path(p).name==name] != [digest(a.model/name)]:
                raise ValueError('Layer model identity mismatch')
    prompt = a.head_root/'prompt.i32'
    data = prompt.read_bytes()
    count = prompt_identity(data,prior['prompt_sha256'])
    report = dict(completed=False,source=source,gpu_uuid=a.gpu,artifacts=identities,
                  graphs=False,mtp=False,prompt_tokens=count,rows=[],comparisons=[],
                  note='Sparse diagnostic. exact retains mixed experts; differences are not defect evidence.')
    traces = []; projections = []
    try:
        for i,(weight,kv,mode,fmt) in enumerate(MATRIX):
            directory = a.output/f'state-{i}'; directory.mkdir()
            log = directory/'run.log'
            command = [sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),'/usr/local/cuda/lib64',
                       str(a.binary),str(a.model),weight,kv,str(prompt),str(directory)]
            if a.projection: command.append('--projection')
            with log.open('x') as out:
                result = run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',INKLEBERRY_TEST_GPU_UUID=a.gpu,
                              INKLEBERRY_TEST_TIMEOUT_SECONDS='1200'),timeout=1230,stdout=out,stderr=subprocess.STDOUT)
            if result.returncode: raise ValueError('Native layer capture failed: '+str(log))
            rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
            if len(rows) != 1: raise ValueError('Missing capture receipt')
            state = prior['states'][i]
            if (state['weight'],state['kv']) != (weight,kv): raise ValueError('Prior state identity mismatch')
            receipt(rows[0],dict(kind='layer-state',weight_mode=mode,kv_format=fmt,graphs=False,runs=3,
                    traced_runs=2,prompt_tokens=count,position=state['receipt']['position'],
                    selected=state['receipt']['selected'],records=len(expected(count)),observer_preserved_state=True))
            if digest(directory/'norm.f32') != state['hashes']['norm.f32']:
                raise ValueError('Eager/observed final state differs from frozen graphs-on state')
            trace = load(directory,count)
            for ext in ['bin','jsonl']:
                if digest(directory/f'trace-1.{ext}') != digest(directory/f'trace-2.{ext}'):
                    raise ValueError('Trace repetitions differ')
            # Reconcile the traced selected row with the captured final batch.
            width = (count-1)%8+1
            selected_norm = (directory/'norm.f32').read_bytes()[(width-1)*2304*4:]
            if trace[count-1,48,'final_norm'] != selected_norm:
                raise ValueError('Selected normalized state differs from trace')
            hashes = {n:digest(directory/n) for n in ['norm.f32','trace-1.bin','trace-1.jsonl','trace-2.bin','trace-2.jsonl']}
            detail = None
            if a.projection:
                previous = projection_prior['rows'][i]
                if (previous['weight'],previous['kv']) != (weight,kv) or any(hashes[n]!=previous['hashes'][n] for n in hashes):
                    raise ValueError('Projection observer changed the prior layer traces')
                suffixes = ['json','x.f16','weights.f16','source.bin','y.f32']+(['scales.bin'] if mode==2 else [])
                for suffix in suffixes:
                    names = [f'projection-{r}.{suffix}' for r in (1,2)]
                    values = [digest(directory/n) for n in names]
                    if values[0]!=values[1]: raise ValueError('Projection operands/repetitions differ')
                    hashes.update(zip(names,values))
                detail = analyse(directory)
                if detail['meta']['kind']!=mode or detail['meta']['batch']!=2048:
                    raise ValueError('Projection operator identity changed')
                if (directory/'projection-1.y.f32').read_bytes()!=trace[0,0,'qrgs']:
                    raise ValueError('Projection output disagrees with layer trace')
                projections.append(dict(reference=detail['reference'],observed=detail['observed']))
                detail.pop('observed')
                for key in ['reference','bounds']:
                    values=detail.pop(key);name=key+'.f64'
                    with (directory/name).open('xb') as f: f.write(struct.pack('<'+'d'*len(values),*values))
                    hashes[name]=digest(directory/name)
                if detail['arithmetic']['bound_violations']:
                    report['projection_failure']=detail
                    raise ValueError('Projection arithmetic exceeds the predeclared FP32 bound')
            report['rows'].append(dict(weight=weight,kv=kv,native=rows[0],hashes=hashes,projection=detail))
            traces.append(trace)
            print(json.dumps(report['rows'][-1]),flush=True)
        for left,right,label in [(0,3,'weights-fp8-kv'),(1,2,'weights-bf16-kv'),(0,1,'kv-nvfp4'),(3,2,'kv-exact')]:
            result = compare(traces[left],traces[right])
            report['comparisons'].append(dict(label=label,left=left,right=right,**result))
            print(json.dumps(dict(label=label,first_difference=result['first_difference'])),flush=True)
        if a.projection:
            report['projection_controls']=controls(report['rows'])
            report['projection_decomposition']=[dict(label=label,**decomposition(projections[left],projections[right])) for left,right,label in [(0,3,'weights-fp8-kv'),(1,2,'weights-bf16-kv')]]
        for path,sha in identities.items():
            if digest(Path(path)) != sha: raise ValueError('Input changed')
        for i,row in enumerate(report['rows']):
            for name,sha in row['hashes'].items():
                if digest(a.output/f'state-{i}'/name) != sha: raise ValueError('Trace changed')
        if verify(ROOT,a.source_revision,a.source_manifest) != source: raise ValueError('Source changed')
        report['completed'] = True
    except BaseException as e:
        report['failure'] = str(e); raise
    finally: (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['binary','head-root','model','output']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path);p.add_argument('--projection',type=Path);a=p.parse_args()
    if sys.platform != 'linux' or sys.byteorder != 'little': p.error('Little-endian native Linux required')
    for name in ['binary','head_root','model']: setattr(a,name,getattr(a,name).resolve(strict=True))
    if a.projection: a.projection=a.projection.resolve(strict=True)
    a.output = a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    campaign(a)
if __name__ == '__main__': main()
