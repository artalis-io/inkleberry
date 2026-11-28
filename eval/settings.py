"""One frozen evaluation profile; emits adapter-only definitions, never engine policy."""
import hashlib
import json
from pathlib import Path
import sys

PATH=Path(__file__).with_name('profile.json')


def load():
    data=PATH.read_bytes();value=json.loads(data)
    expected={'version':1,'weight_profile':'nvfp4-mtp','execution_profile':'fp8-graph',
              'context_tokens':32768,'max_output_tokens':2048,'temperature':0,'top_p':0.95,
              'top_k':0,'seed':42,'draft_tokens':7,'adaptive':1,'prompt_lookup':1,
              'spec_threshold':0.8,'enable_thinking':0,'thinking_effort':0}
    if value!=expected or any(type(value[k]) is not type(v) for k,v in expected.items()):
        raise ValueError('Profile changed: create/review a new version before evaluation')
    return value,hashlib.sha256(data).hexdigest()


def emit(path):
    value,digest=load()
    lines=['/* Evaluation-only generated profile. */',f'#define IFN_EVAL_PROFILE_SHA "{digest}"']
    for key,item in value.items():
        literal=json.dumps(item)
        if type(item) is float:literal+='f'
        lines.append(f'#define IFN_EVAL_{key.upper()} {literal}')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':emit(Path(sys.argv[1]))
