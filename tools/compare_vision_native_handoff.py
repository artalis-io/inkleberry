#!/usr/bin/env python3
"""Qualify the native seam against identical-input replay; report CPU-feature drift."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json,math,struct,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def receipt(n,policy):
 if n.get('format_version')!=1 or n.get('cleanup') is not True:raise ValueError('incomplete native cleanup')
 for key in ['vision_profile','handoff','golden_checks','cancellation_stages']:
  if n.get(key)!=policy[key]:raise ValueError('incorrect native contract '+key)
 if n.get('cases')!=7 or n.get('teacher_forced')!=policy['teacher_forced'] or n.get('semantic_tasks')!=3:raise ValueError('incomplete native cases')
 if len(n.get('greedy_heads',[]))!=7 or any(not isinstance(t,int) or t<0 or t>200057 for t in n['greedy_heads']):raise ValueError('incomplete greedy heads')
 if n.get('mode') not in [0,2] or n.get('kv_format') not in [0,1]:raise ValueError('wrong decoder profile')

def exact_replay(captures,left,right):
 rows=[(pos,stage,raw) for (case,pos,stage),raw in captures.items() if case==left]
 if len(rows)!=68:raise ValueError('incomplete replay coverage')
 return sum(raw==captures[(right,pos,stage)] for pos,stage,raw in rows)

def task_inputs(directory,policy):
 prompts=json.loads((directory/'prompts.json').read_text())
 tasks=prompts.get('tasks',[])
 if prompts.get('format_version')!=1 or prompts.get('image_case')!=12 or prompts.get('image_tokens')!=512 or len(tasks)!=3 or {t['name'] for t in tasks}!=set(policy['semantic_tasks']):raise ValueError('missing/duplicate semantic tasks')
 for task in tasks:
  raw=(directory/(task['name']+'.tokens')).read_bytes()
  if hashlib.sha256(raw).hexdigest()!=task['sha256']:raise ValueError('changed prompt')
  values=list(map(int,raw.split()));n,first,count,budget=values[:4];ids=values[4:]
  if n!=len(ids) or not 0<n<=4096 or count!=512 or budget!=policy['semantic_budget'] or first<0 or first+count>n or task.get('prompt_tokens')!=n or task.get('span')!=first:raise ValueError('invalid prompt metadata')
  if any(t<0 or t>200057 or (t==200054)!=(first<=i<first+count) for i,t in enumerate(ids)):raise ValueError('invalid placeholder coverage')
 return tasks

def paired_replay(directory):
    """Compare native attachments with diagnostic replay, then quantify FP32 feature drift."""
    captures = {}
    widths = {'embedding': 2304, 'attention_input': 2304, 'key_projection': 1024,
              'final_norm': 2304}
    positions = [0, *range(2046, 2052), *range(2060, 2069)]
    for case in range(6):
        expected = [(pos, stage, width) for pos in positions for stage, width in widths.items()]
        expected += [(pos, 'logits', 200058) for pos in range(2065, 2069)]
        for pos, stage, width in expected:
            path = directory / f'case-{case}-p{pos}-{stage}.f32'
            raw = path.read_bytes()
            if len(raw) != 4 * width or not all(math.isfinite(x[0]) for x in struct.iter_unpack('<f', raw)):
                raise ValueError(f'invalid capture {path}')
            captures[case, pos, stage] = raw

    for left_start, right_start, size in ((2047, 2061, 4), (2063, 2047, 2)):
        for offset in range(size):
            if captures[0, left_start + offset, 'embedding'] != captures[3, right_start + offset, 'embedding']:
                raise ValueError('image feature rows changed when the image order was swapped')

    orders = []
    for native, replay, reference in ((0, 1, 2), (3, 4, 5)):
        matched = exact_replay(captures, native, replay)
        if matched != 68:
            raise ValueError(f'paired same-input replay {native}/{replay}: {matched}/68')
        max_rmse = dict.fromkeys((*widths, 'logits'), 0.0)
        top1 = 0
        for (case, pos, stage), raw in captures.items():
            if case != native:
                continue
            actual = struct.unpack('<' + 'f' * (len(raw) // 4), raw)
            expected = struct.unpack('<' + 'f' * len(actual), captures[reference, pos, stage])
            squared_error = math.fsum((x-y)**2 for x, y in zip(actual, expected))
            energy = math.fsum(y*y for y in expected)
            max_rmse[stage] = max(max_rmse[stage], math.sqrt(squared_error / max(energy, 1e-30)))
            if stage == 'logits':
                top1 += max(range(len(actual)), key=actual.__getitem__) == max(
                    range(len(expected)), key=expected.__getitem__)
        orders.append(dict(order='2x2 then 1x2' if native == 0 else '1x2 then 2x2',
                           exact=matched, total=68, cpu_feature_logit_top1_matches=top1,
                           teacher_forced_steps=4, cpu_feature_max_relative_rmse=max_rmse))
    return {'format_version': 1, 'swapped_feature_rows_exact': 6, 'orders': orders}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['native','output']:p.add_argument('--'+key,type=Path,required=True)
 for key in ['checkpoint','transformers-source','prompts']:p.add_argument('--'+key,type=Path)
 p.add_argument('--pair',action='store_true',help='check paired native handoff captures')
 a=p.parse_args()
 if a.output.exists():p.error('preserve existing report')
 if a.pair:
  a.output.write_text(json.dumps(paired_replay(a.native),indent=2)+'\n')
  return
 if not all([a.checkpoint,a.transformers_source,a.prompts]):
  p.error('single-image comparison requires --checkpoint, --transformers-source and --prompts')
 policy=json.loads((ROOT/'test/fixtures/vision-native-handoff-policy.json').read_text());n=json.loads((a.native/'native.json').read_text());receipt(n,policy)
 expected=set();captures={}
 positions=[0]+list(range(2046,2052))+list(range(2060,2069))
 stages={'embedding':2304,'attention_input':2304,'key_projection':1024,'final_norm':2304}
 for case in range(7):
  for pos in positions:
   for stage,width in stages.items():
    name=f'case-{case}-p{pos}-{stage}.f32';expected.add(name);raw=(a.native/name).read_bytes()
    if len(raw)!=width*4:raise ValueError('incomplete capture '+name)
    captures[(case,pos,stage)]=raw
  for pos in range(2065,2069):
   name=f'case-{case}-p{pos}-logits.f32';expected.add(name);raw=(a.native/name).read_bytes()
   if len(raw)!=200058*4:raise ValueError('incomplete logits')
   captures[(case,pos,'logits')]=raw
 if {x.name for x in a.native.glob('*.f32')}!=expected:raise ValueError('missing/extra capture coverage')
 for raw in captures.values():
  if not all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',raw)):raise ValueError('nonfinite capture')
 report=dict(format_version=1,policy=policy,passed=False,failures=[],exact_replay=[],cpu_feature_diagnostics=[],semantic=[],native_receipt_sha256=hashlib.sha256((a.native/'native.json').read_bytes()).hexdigest())
 for left,right in policy['same_input_cases']:
  matched=exact_replay(captures,left,right)
  report['exact_replay'].append(dict(native=left,replay=right,matched=matched,total=68))
  if matched!=68 or n['greedy_heads'][left]!=n['greedy_heads'][right]:report['failures'].append(f'same-input replay {left}/{right}')
 for left,right in policy['cpu_feature_cases']:
  rows=[]
  for (case,pos,stage),raw in captures.items():
   if case!=left:continue
   y=captures[(right,pos,stage)]
   x=struct.unpack('<'+'f'*(len(raw)//4),raw);y=struct.unpack('<'+'f'*(len(y)//4),y)
   delta=math.fsum((u-v)**2 for u,v in zip(x,y));den=math.fsum(v*v for v in y)
   item=dict(position=pos,stage=stage,relative_rmse=math.sqrt(delta/max(den,1e-30)),bit_exact=raw==captures[(right,pos,stage)])
   if stage=='logits':item.update(native_top1=max(range(len(x)),key=x.__getitem__),cpu_feature_top1=max(range(len(y)),key=y.__getitem__))
   rows.append(item)
  report['cpu_feature_diagnostics'].append(dict(native=left,cpu_features=right,rows=rows))
 # Offline tokenizer only, not a second inference/reference model.
 os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
 sys.path.insert(0,str(a.transformers_source/'src'))
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(a.checkpoint,local_files_only=True,trust_remote_code=False)
 for task in task_inputs(a.prompts,policy):
  values=list(map(int,(a.native/(task['name']+'.output')).read_text().split()));count,elapsed=values[:2];ids=values[2:]
  if count!=len(ids) or not 0<count<=policy['semantic_budget'] or elapsed<=0 or any(t<0 or t>200057 for t in ids):raise ValueError('invalid generated output')
  text=t.decode(ids,skip_special_tokens=True);ok=all(word in text.casefold() for word in policy['semantic_tasks'][task['name']])
  report['semantic'].append(dict(name=task['name'],text=text,tokens=count,elapsed_ns=elapsed,passed=ok))
  if not ok:report['failures'].append('semantic '+task['name'])
 report['passed']=not report['failures'];a.output.write_text(json.dumps(report,indent=2)+'\n')
 if not report['passed']:raise SystemExit('Native V2 qualification failed; preserved report')
if __name__=='__main__':main()
