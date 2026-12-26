# SPDX-License-Identifier: Apache-2.0
"""S-V17. Offline image-template and channel audit of frozen S-V16 evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import displacement
import http_answers
import http_stability
import vision
from http_hot import RUNS, require

REPORTS = {'charts': 'c4049f84ea59b057821e021074e159734658c21af3d7876b376b39418c168883',
           'answers': '735fa98108ba092b21251149082ca01c5302497a0d57aedf0c4eb1b3fef233e6'}
INPUTS = {'charts': '9fa83e65e25cbef8068364728ddfdb4673b4727ae322c5904692390e7564d1b8',
          'answers': 'd99f77bcc868c0835d733940fe24e0e635a743ed95814c31642c7ae870c2d2cb'}
MODEL, TEXT, EOS, THINK, END = 200001, 200004, 200006, 200008, 200010


def sections(ids):
    """Only closed text sections qualify for a last-section diagnostic."""
    parts = []
    at = 0
    while at < len(ids):
        if ids[at] == EOS:
            require(parts and at == len(ids)-1, 'unexpected EOS')
            return parts, True
        require(ids[at] == MODEL and at+1 < len(ids) and ids[at+1] in (TEXT, THINK),
                'invalid section header')
        tag = ids[at+1]
        at += 2
        start = at
        while at < len(ids) and 0 <= ids[at] < 200000:
            at += 1
        parts.append((tag, ids[start:at]))
        if at < len(ids):
            require(ids[at] == END, 'invalid section boundary')
            at += 1
    require(parts, 'empty generation')
    return parts, False


def oracle(model):
    from transformers import AutoTokenizer
    template = model/'chat_template.jinja'
    require(vision.digest(template) == '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc',
            'Small template')
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)

    def render(body):
        ids = tok.apply_chat_template(body['messages'], chat_template=template.read_text(),
                                      tokenize=True, add_generation_prompt=True,
                                      reasoning_effort='none', return_dict=False)
        if 200054 in ids:
            require(ids.count(200054) == 1, 'image slots')
            pos = ids.index(200054)
            ids[pos:pos+1] = [200054]*512
        return ids
    return render


def replay(driver, model, body, prompt, ids, complete, expected):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root/'request').write_text(json.dumps(body))
        (root/'tokens').write_text(' '.join(map(str, ids)))
        for opt in (False, True):
            mode = ('image' if complete else 'image-limit') + ('-reasoning' if opt else '')
            proc = subprocess.run([driver, root/'request', root/'tokens', mode, model/'tokenizer.json'],
                                  check=True, capture_output=True, timeout=30)
            result = json.loads(proc.stdout)
            require(result['prepared_status'] == result['status'] == result['live'] == 0,
                    'native adapter failed')
            require(result['prompt_tokens'] == prompt, 'template token mismatch')
            for channel, value in expected.items():
                target = value if opt or channel == 'content' else ''
                require(result['message'][channel] == target and
                        ''.join(d.get(channel, '') for d in result['deltas']) == target,
                        'channel mismatch')
            if not opt:
                require(all('reasoning_content' not in d for d in result['deltas']), 'reasoning delta')


def audit(root, model, driver):
    tokenizer = vision.tokenizer(model)
    render = oracle(model)
    bodies, targets = http_answers.fixtures(lambda body: len(render(body)))
    results, checked = {}, set()
    for name, study in [('charts', http_stability), ('answers', http_answers)]:
        path = root/(name+'.json')
        require(displacement.digest(path) == REPORTS[name], 'S-V16 report hash')
        planned = list(study.sequence())
        for worker in RUNS:
            directory = root/name/worker
            require(displacement.digest(directory/'inputs.json') == INPUTS[name], 'input hash')
            manifest = json.loads((directory/'inputs.json').read_text())
            answers = json.loads((directory/'answers.json').read_text())
            groups = displacement.groups(directory)
            calls = 0
            for (row, group, _), answer, (arm, key, budget) in zip(groups, answers, planned, strict=True):
                calls += len(group)
                require((row['arm'], row['key']) == (arm, key) == (answer['arm'], answer['key'])
                        and len(group) == answer['generated'] <= budget, 'schedule drift')
                if not key.startswith('visual_'):
                    continue
                ids = tuple(step[-1] for step in group)
                item = (name, key)
                if item not in results:
                    body = bodies[key]
                    prompt = render(body)
                    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                    require(manifest[key] == [len(prompt), digest], 'fixture drift')
                    parts, complete = sections(ids)
                    require(complete or len(ids) == budget, 'early cutoff')
                    text = [tokenizer.decode(tokens) for tag, tokens in parts if tag == TEXT]
                    thought = [tokenizer.decode(tokens) for tag, tokens in parts if tag == THINK]
                    content = ''.join(text)
                    replay(driver, model, body, prompt, ids, complete,
                           dict(content=content, reasoning_content=''.join(thought)))
                    passed = complete and content.strip().lower() == targets[key]
                    last = complete and bool(text) and text[-1].strip().lower() == targets[key]
                    results[item] = (ids, content.strip(), passed, last, len(text), len(thought), complete)
                prior = results[item]
                require(row['n'] == manifest[key][0] and prior[:3] == (ids, answer['answer'], answer['passed']),
                        'saved HTTP response or token drift')
                checked.add((name, worker, calls))
            require(calls == json.loads(path.read_text())['calls'], 'forward count')
    summary = {}
    for (name, key), (_, _, passed, last, texts, thoughts, complete) in results.items():
        arm = 'limited' if name == 'charts' else 'direct' if key.endswith('_direct') else 'extended'
        counts = summary.setdefault(arm, Counter())
        counts.update(cases=1, strict=int(passed), last_text=int(last), incomplete=int(not complete),
                      multiple_text=int(texts > 1), thinking=int(thoughts > 0))
    return dict(observations=len(checked), unique=len(results), summary=summary)


if __name__ == '__main__':
    _, root, model, driver = sys.argv
    print(json.dumps(audit(Path(root), Path(model), Path(driver)), indent=2))
