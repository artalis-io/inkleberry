#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Bounded native long-output qualification at B2/B4; no kernel or serving changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from qualify_batch2 import analyze_mma_profile, require
from request_latency import latency
from run_batch2 import digest, gpu_admission
from semantic_acceptance import check_answer, compile_and_test, unique_object

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 8192
MINIMUM = 2048
# Freeze these before inference. Native execution sees prompts, never oracle code.
NUMBERS = list(range(1000,1512))
ROWS = [f'R{i:03d}|{(i*7919+104729)%1000000:06d}|lane-independent' for i in range(256)]
EXTRACT = [f'K{i:03d}={100000+i*37}' for i in range(256)]
CODE = '\n'.join(f'int ifn_value_{i:03d}(void) {{ return {i*7+3}; }}' for i in range(96)) + '''
int max_int_array(const int *a, size_t n) {
    int result = a[0];
    for (size_t i = 1; i < n; i++) if (a[i] > result) result = a[i];
    return result;
}'''
CASES = [
    ('json', 'Return only a JSON array containing every integer from 1000 through 1511 inclusive, in ascending order. Write every integer explicitly. Do not abbreviate, summarize, use ellipses or add commentary.'),
    ('copy', 'Copy all the following records exactly, one per line, in the same order. No title, code fence, commentary, omissions or ellipses.\n'+'\n'.join(ROWS)),
    ('code', 'Return complete C11 source with <stddef.h> and no main. Define exactly 96 externally visible functions named ifn_value_000 through ifn_value_095. Each takes void and returns int; function number i returns i*7+3 as a literal integer. Write every function explicitly without macros or abbreviations. Then implement int max_int_array(const int *a, size_t n), n >= 1, returning the largest element, including all-negative inputs, without modifying a. No explanation.'),
    ('extraction', 'Extract only the records marked KEEP, preserving order, with exactly KEY=VALUE on each line. No title, code fence, omissions, ellipses or commentary.\n'+'\n'.join(f'DROP X{i:03d}={i}\nKEEP {row}' for i,row in enumerate(EXTRACT)))
]


def answer(raw, meta):
    require(all(type(meta.get(k)) is int for k in ('semantic_version','finish_reason','max_output_tokens')) and
            meta['semantic_version'] == 1 and
            meta['finish_reason'] == 1 and type(meta.get('generated_tokens')) is int and
            MINIMUM <= meta['generated_tokens'] < BUDGET and meta.get('max_output_tokens') == BUDGET,
            'short, truncated, non-EOS or invalid long generation')
    require(raw.count('<|content_text|>') == 1, 'missing/duplicate answer channel')
    prefix,tail = raw.split('<|content_text|>')
    require(prefix == '<|message_model|>' or prefix.startswith('<|message_model|><|content_thinking|>'), 'invalid response prefix')
    text,sep,suffix = tail.partition('<|end_message|>')
    require(sep and suffix.strip() == '<|content_model_end_sampling|>' and '<|' not in text and '\ufffd' not in text,
            'invalid/incomplete response framing')
    return text.strip()


def score(case, text, image):
    if case == 'json':
        value = json.loads(text,object_pairs_hook=unique_object)
        require(isinstance(value,list) and all(type(x) is int for x in value) and value == NUMBERS,
                'incorrect JSON sequence')
    elif case == 'copy':
        require(text.splitlines() == ROWS, 'copy differs from authoritative records')
    elif case == 'extraction':
        require(text.splitlines() == EXTRACT, 'incorrect extracted records/order')
    elif case == 'code':
        code = check_answer('code',text)
        # Independent literal oracle covers every generated helper, not only max().
        functions = re.findall(r'int\s+ifn_value_(\d{3})\s*\(\s*void\s*\)\s*\{\s*return\s+(\d+)\s*;\s*\}',code)
        require(functions == [(f'{i:03d}',str(i*7+3)) for i in range(96)], 'missing/incorrect generated functions')
        # Exercise all helper bodies in the existing restricted compiler harness.
        renamed=re.sub(r'\bmax_int_array\b','ifn_long_max_int_array',code)
        checks=' || '.join(f'ifn_value_{i:03d}() != {i*7+3}' for i in range(96))
        wrapper='\nint max_int_array(const int *a, size_t n) { if ('+checks+') return 0; return ifn_long_max_int_array(a,n); }'
        compile_and_test(renamed+wrapper,image)
    else:
        raise ValueError('unknown long case')


def assess(out, width, image, run):
    records = [json.loads(line) for line in (out/'run.jsonl').read_text().splitlines() if line.startswith('{')]
    result = {'suite':'mma-long-v1','width':width,'passed':False,'assessment_complete':False,
              'promotion_ready':False,'minimum_generated_tokens':MINIMUM,'output_budget':BUDGET,'results':[]}
    try:
        result['isolation'] = analyze_mma_profile(records,run,long_width=width)
    except (ValueError,KeyError,TypeError) as exc:
        result['isolation_error'] = str(exc)
    for index,(case,_) in enumerate(CASES):
        for profile in ['legacy','mma']:
            stem=f'{profile}-{index//width}-{index%width}'; row={'case':case,'profile':profile,'passed':False}
            try:
                meta=json.loads((out/(stem+'.json')).read_text()); raw=(out/(stem+'.txt')).read_text()
                text=answer(raw,meta)
                require(isinstance(meta.get('times'),list) and len(meta['times'])==meta['generated_tokens'], 'missing timeline')
                row.update(generated_tokens=meta['generated_tokens'],answer_sha256=hashlib.sha256(text.encode()).hexdigest(),
                           raw_sha256=digest(out/(stem+'.txt')),latency=latency(meta['times']))
                score(case,text,image); row['passed']=True
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                row['error']=str(exc)
            result['results'].append(row)
    result['assessment_complete']=True
    result['passed']='isolation' in result and run.get('source_unchanged') is True and all(r['passed'] for r in result['results'])
    result['scope']='Natural greedy EOS outputs, fixed profiles, exact within-profile replay; no performance, HTTP or high-precision reference claim.'
    return result


def campaign(model,gpu,pids,out,image,width):
    out.mkdir(parents=True,exist_ok=False)
    image_id=subprocess.check_output(['docker','image','inspect',image,'--format={{.Id}}'],text=True,timeout=30).strip()
    prompts=out/'prompts';prompts.mkdir()
    for index,(_,prompt) in enumerate(CASES): (prompts/f'{index}.txt').write_text(prompt)
    manifest={'suite':'mma-long-v1','width':width,'output_budget':BUDGET,'minimum_generated_tokens':MINIMUM,
              'peer_mask_after_tokens':1024,'collocated_repetitions':3,'code_image_id':image_id,
              'prompt_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in CASES},
              'started_at':time.time(),'assessment_complete':False}
    with (out/'build.log').open('x') as log:
        subprocess.run(['make','-j8','CUDA_ARCH=120a',f'.build/batch-long-{width}'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=ROOT/f'.build/batch-long-{width}'
    files=['test/batch2_native.c','test/batch2_activation.h', 'src/engine/batch_history.h', 'src/engine/batch_activation.h','test/batch2_tasks.h','test/batch2_token_clock.h',
           'src/engine/engine_forward_phases.h','cuda/kernels_gemv.cu','cuda/kernels_inkling.cu',
           'tools/run_mma_long.py','tools/qualify_batch2.py','tools/request_latency.py','tools/semantic_acceptance.py']
    manifest.update(binary_sha256=digest(binary),checkpoint_sha256=digest(model/'model-00001-of-00001.safetensors'),
                    tokenizer_sha256=digest(model/'tokenizer.json'),source_sha256={f:digest(ROOT/f) for f in files})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import fcntl
    with open('/tmp/inference-hillclimb.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        gpu_admission(active,gpu,'mma-profile',pids,free)
        started=time.monotonic()
        with (out/'run.jsonl').open('x') as stdout,(out/'run.stderr').open('x') as stderr:
            try:
                proc=subprocess.run([str(binary),str(model),'--mma-profile'],cwd=ROOT,timeout=3600,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,INKLEBERRY_TEST_BATCH2_TASK_PROMPTS=str(prompts),INKLEBERRY_TEST_BATCH2_TASK_OUT=str(out)),stdout=stdout,stderr=stderr)
                code=proc.returncode
            except subprocess.TimeoutExpired:
                code=-1
        run={'exit_code':code,'seconds':time.monotonic()-started,'gpu_uuid':gpu,'resident_pids':pids,
             'free_mib_before':free,'execution_scope':'shared_correctness_only','raw_sha256':digest(out/'run.jsonl'),
             'source_unchanged':manifest['binary_sha256']==digest(binary) and
                                all(manifest['source_sha256'][f]==digest(ROOT/f) for f in files)}
        (out/'run-report.json').write_text(json.dumps(run,indent=2)+'\n')
    result=assess(out,width,image_id,run)
    (out/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path);parser.add_argument('--gpu',required=True)
    parser.add_argument('--resident-pids',type=int,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--width',type=int,choices=[2,4],required=True)
    parser.add_argument('--code-image',required=True);args=parser.parse_args()
    try: result=campaign(args.model,args.gpu,args.resident_pids,args.out.resolve(),args.code_image,args.width)
    except (ValueError,OSError,subprocess.SubprocessError) as exc: raise SystemExit(str(exc)) from exc
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
