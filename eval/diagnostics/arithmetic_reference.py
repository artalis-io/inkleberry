#!/usr/bin/env python3
"""Post-assessment diagnosis only. Never changes held-out scores or consumes reserve."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
from settings import load as load_profile
from run import read_split, jobs, receipts as native_receipts
from score import score

REFERENCE_REVISION = 'b62646bbda836d467060b7e3d64028202079b77d'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_default(value):
    return sorted(value) if isinstance(value, set) else str(value)


def select(corpus, assessment):
    tasks, _ = read_split(corpus, 'assessment')
    report = json.loads((assessment / 'report.json').read_text())
    manifest = json.loads((assessment / 'manifest.json').read_text())
    if not report['execution_complete'] or manifest['corpus']['splits']['assessment']['sha256'] != sha(corpus / 'assessment.jsonl'):
        raise ValueError('Incomplete assessment or changed corpus')
    outcomes = {x['id']: x for x in report['cases']}
    selected = []
    for task in tasks:
        if task['category'] != 'arithmetic':
            continue
        values = re.fullmatch(r'Calculate \((-?\d+) \* (-?\d+)\) - \((-?\d+) \* (-?\d+)\) \+ \((-?\d+)\)\. Return only the signed integer, with no explanation\.', task['prompt'])
        if not values or task['kind'] != 'integer':
            raise ValueError('Unexpected arithmetic task schema')
        a, b, c, d, e = map(int, values.groups())
        if a * b - c * d + e != task['expected']:
            raise ValueError('Incorrect original arithmetic oracle')
        selected.append(dict(task, diagnostic_role='failed-assessment' if not outcomes[task['id']]['passed'] else 'positive-control'))
    if len(selected) != 20 or sum(x['diagnostic_role'] == 'failed-assessment' for x in selected) != 19:
        raise ValueError('Expected 19 failures and one positive control from original assessment')
    return selected


def pinned_reference(source):
    if subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() != REFERENCE_REVISION:
        raise ValueError('Wrong reference revision')
    if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Reference checkout is dirty')
    import transformers
    if not Path(transformers.__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError('Wrong imported reference implementation')
    return transformers


def prepare(a):
    selected = select(a.corpus, a.assessment)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.output.resolve().is_relative_to(EVAL.parent):
        raise ValueError('Diagnostic artifacts must remain outside checkout')
    transformers = pinned_reference(a.reference_source)
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    exporter = a.output / 'prompt-tokens'
    subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-I' + str(a.sdk / 'include'),
                    str(Path(__file__).with_name('prompt_tokens.c')), str(a.sdk / 'lib/libinkleberry.a'), '-lm', '-o', str(exporter)], check=True)
    old = {x['id']: x for x in map(json.loads, (a.assessment / 'receipts.jsonl').read_text().splitlines()) if x.get('kind') == 'result'}
    for task in selected:
        native = json.loads(subprocess.check_output([str(exporter), str(a.model / 'tokenizer.json'), task['prompt']], text=True))
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': task['prompt']}], tokenize=False, reasoning_effort='none')
        # Official template does not append a generation prefix. Match the explicit
        # no-thinking prefix used by the native public chat encoder, then verify IDs.
        reference = tokenizer.encode(rendered + '<|message_model|><|content_text|>', add_special_tokens=False)
        if native != reference or len(native) != old[task['id']]['input_tokens']:
            raise ValueError('Input token mismatch: ' + task['id'])
        task['prompt_ids'] = native
    (a.output / 'tasks.json').write_text(json.dumps(selected, indent=2) + '\n')
    jobs(a.output / 'prompts.jobs', selected)
    profile, _ = load_profile()
    profiles = {
        'source-bf16-ar': dict(profile, weight_profile='exact-ar', execution_profile='bf16-eager', draft_tokens=0, adaptive=0, prompt_lookup=0),
        'production-ar': dict(profile, weight_profile='nvfp4-ar', draft_tokens=0, adaptive=0, prompt_lookup=0),
    }
    for name, value in profiles.items():
        directory = a.output / name
        directory.mkdir()
        payload = json.dumps(value, indent=2) + '\n'
        (directory / 'profile.json').write_text(payload)
        lines = [f'#define IFN_EVAL_PROFILE_SHA "{hashlib.sha256(payload.encode()).hexdigest()}"']
        for key, item in value.items():
            literal = json.dumps(item) + ('f' if type(item) is float else '')
            lines.append(f'#define IFN_EVAL_{key.upper()} {literal}')
        (directory / 'profile.h').write_text('\n'.join(lines) + '\n')
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
                        '-I' + str(a.sdk / 'include'), '-I' + str(directory), str(EVAL / 'client.c'),
                        '-L' + str(a.sdk / 'lib'), '-Wl,-rpath,' + str(a.sdk / 'lib'), '-linkleberry_backend',
                        '-o', str(directory / 'client')], check=True)
    record = dict(kind='post-assessment-diagnostic', reference_revision=REFERENCE_REVISION,
                  original_report_sha256=sha(a.assessment / 'report.json'), original_manifest_sha256=sha(a.assessment / 'manifest.json'),
                  tasks_sha256=sha(a.output / 'tasks.json'), script_sha256=sha(__file__),
                  provider_sha256=sha(a.sdk / 'lib/libinkleberry_backend.so.1'),
                  model_sha256={name: sha(a.model / name) for name in ('tokenizer.json', 'model-00001-of-00001.safetensors', 'mtp.safetensors')},
                  note='19 observed failures plus one positive control. No held-out claim, original score unchanged. Native exact retains packed experts; reference officially dequantizes experts to BF16.')
    (a.output / 'preflight.json').write_text(json.dumps(record, indent=2) + '\n')


def chunks(tokens):
    at = 0
    while at < len(tokens):
        remaining = len(tokens) - at
        count = min(2048, (remaining - 1) & ~7) if remaining > 32 else min(8, remaining)
        yield tokens[at:at + count]
        at += count


def reference(a):
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('Offline execution required')
    transformers = pinned_reference(a.reference_source)
    import torch
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tasks = json.loads((a.output / 'tasks.json').read_text())
    preflight = json.loads((a.output / 'preflight.json').read_text())
    if sha(a.output / 'tasks.json') != preflight['tasks_sha256']:
        raise ValueError('Changed diagnostic inputs')
    config = transformers.Inkling2LoopConfig.from_pretrained(a.model, local_files_only=True)
    envelope = getattr(config, 'quantization_config', None)
    if envelope is not None:
        delattr(config, 'quantization_config')
    model, loading = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        a.model, config=config, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, use_kernels=False, attn_implementation='eager',
        experts_implementation='eager', output_loading_info=True)
    (a.output / 'reference-loading.json').write_text(json.dumps(dict(loading=loading, ignored_quantizer_envelope=envelope), default=json_default, indent=2) + '\n')
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Incomplete reference model loading')
    model.to('cuda:0').eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    budget = load_profile()[0]['max_output_tokens']
    with (a.output / 'reference.jsonl').open('x') as receipts, torch.inference_mode():
        for task in tasks:
            start = time.monotonic_ns()
            cache = None
            for part in chunks(task['prompt_ids']):
                out = model(input_ids=torch.tensor([part], device='cuda:0'), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.cache
            generated = []
            for i in range(budget):
                logits = out.logits[0, -1].float()
                if logits.numel() != 200058 or not torch.isfinite(logits).all():
                    raise ValueError('Invalid reference logits')
                token = int(logits.argmax())
                generated.append(token)
                if token == 200006:
                    break
                out = model(input_ids=torch.tensor([[token]], device='cuda:0'), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.cache
            row = dict(kind='result', id=task['id'], status=0, finish=1 if generated[-1] == 200006 else 2,
                       input_tokens=len(task['prompt_ids']), generated_tokens=len(generated), reused_tokens=0,
                       utf8_replacements=0, overflow=False, reasoning='', content=tokenizer.decode(generated, skip_special_tokens=True),
                       tokens=generated, run_ns=time.monotonic_ns() - start)
            receipts.write(json.dumps(row) + '\n'); receipts.flush()
            print(json.dumps(dict(id=task['id'], content=row['content'], finish=row['finish'])), flush=True)
            del cache, out
    (a.output / 'reference-runtime.json').write_text(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__,
        max_allocated_bytes=torch.cuda.max_memory_allocated(), eos=200006, greedy=True, thinking=False), indent=2) + '\n')


def report(a):
    tasks = json.loads((a.output / 'tasks.json').read_text())
    result = {'kind': 'post-assessment-diagnostic', 'original_score': '81/100 unchanged', 'reserve_evaluated': False, 'runs': {}}
    paths = {'original-production': a.assessment / 'receipts.jsonl', 'reference-bf16': a.output / 'reference.jsonl',
             **{name: a.output / name / 'receipts.jsonl' for name in ('source-bf16-ar', 'production-ar')}}
    for name, path in paths.items():
        if name in ('source-bf16-ar', 'production-ar'):
            rows = native_receipts(path, tasks, sha(path.parent / 'profile.json'), 2048)
        else:
            rows = [x for x in map(json.loads, path.read_text().splitlines()) if x.get('kind') == 'result' and x.get('id') != '_warmup']
        lookup = {x['id']: x for x in rows}
        if len(lookup) != len(rows) or any(t['id'] not in lookup for t in tasks):
            raise ValueError('Missing or duplicated diagnostic receipts')
        cases = [dict(score(t, lookup[t['id']], 2048), content=lookup[t['id']]['content'], expected=t['expected'], diagnostic_role=t['diagnostic_role']) for t in tasks]
        result['runs'][name] = dict(total=len(cases), passed=sum(x['passed'] for x in cases),
            failed_cohort_passed=sum(x['passed'] for x in cases if x['diagnostic_role'] == 'failed-assessment'),
            receipts_sha256=sha(path), cases=cases)
    (a.output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({name: {k: v for k, v in run.items() if k != 'cases'} for name, run in result['runs'].items()}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'reference', 'report'))
    for name in ('corpus', 'assessment', 'model', 'reference-source', 'sdk', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    {'prepare': prepare, 'reference': reference, 'report': report}[a.mode](a)


if __name__ == '__main__':
    main()
