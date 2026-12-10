#!/usr/bin/env python3
"""Pinned-template user image questions for isolated native qualification."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse,hashlib,json
from pathlib import Path
from vision_block_reference import load_reference
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['transformers-source','checkpoint','v0','output']:p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():p.error('preserve existing prompts')
 load_reference(a.transformers_source,a.checkpoint,a.v0)
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained(a.checkpoint,local_files_only=True,trust_remote_code=False)
 a.output.mkdir()
 tasks=[('name','What exact name is written in this image? Answer briefly.',['inkleberry','finn']),('hat','What is the character wearing on its head? Answer briefly.',['hat']),('water','Is the character on water or on a road? Answer briefly.',['water'])]
 report=dict(format_version=1,image_case=12,image_tokens=512,tasks=[])
 for name,question,expected in tasks:
  messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=question)])]
  ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,reasoning_effort='none',return_dict=False)
  if ids.count(200054)!=1:raise ValueError('expected one canonical image marker')
  first=ids.index(200054);ids=ids[:first]+[200054]*512+ids[first+1:]
  text=' '.join(map(str,[len(ids),first,512,96]+ids))+'\n'
  (a.output/(name+'.tokens')).write_text(text)
  report['tasks'].append(dict(name=name,question=question,expected=expected,prompt_tokens=len(ids),span=first,sha256=hashlib.sha256(text.encode()).hexdigest()))
 (a.output/'prompts.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
