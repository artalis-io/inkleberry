#!/usr/bin/env python3
"""S-V2 offline fixture preparation and logit sensitivity report."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import small_vision_native as native
from small_vision_reference import digest, require, WIDTH, PIN, ROOT

CASES = (6, 2051, 514)
VOCAB = 200058
STEPS = 5


QUESTIONS = {
    'name': 'What exact name is written in this image? Answer briefly.',
    'hat': 'What is the character wearing on its head? Answer briefly.',
    'water': 'Is the character on water or on a road? Answer briefly.',
}


def tokenizer(checkpoint):
    from tokenizers import Tokenizer
    path = checkpoint / 'tokenizer.json'
    require(digest(path) == PIN['sha256']['tokenizer.json'], 'Small tokenizer')
    return Tokenizer.from_file(str(path))


def questions(checkpoint, work):
    from transformers import AutoTokenizer
    tokenizer(checkpoint)
    template = checkpoint / 'chat_template.jinja'
    require(digest(template) == '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc',
            'Small template')
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    for name, question in QUESTIONS.items():
        messages = [dict(role='user', content=[dict(type='image'), dict(type='text', text=question)])]
        ids = tok.apply_chat_template(messages, chat_template=template.read_text(), tokenize=True,
                                      add_generation_prompt=True, reasoning_effort='none',
                                      return_dict=False)
        require(ids.count(200054) == 1 and len(ids) <= 3585 and all(0 <= i < VOCAB for i in ids),
                'image prompt')
        first = ids.index(200054)
        ids[first:first+1] = [200054]*512
        (work / (name + '.input')).write_bytes(struct.pack('<4098i', len(ids), first, *ids,
                                                          *([0]*(4096-len(ids)))))


def answers(work, checkpoint):
    tok = tokenizer(checkpoint)
    policy = json.loads((ROOT / 'test/fixtures/vision-native-handoff-policy.json').read_text())
    decoded = {}
    for name in QUESTIONS:
        n, *ids = struct.unpack('<97i', (work / (name + '.output')).read_bytes())
        require(1 <= n <= 96 and all(0 <= i < VOCAB for i in ids[:n]) and not any(ids[n:])
                and 200006 not in ids[:n-1] and (n == 96 or ids[n-1] == 200006), 'generation')
        text = tok.decode(ids[:n], skip_special_tokens=True)
        decoded[name] = dict(text=text, tokens=n, eos=ids[n-1] == 200006,
                             keywords=all(word in text.casefold()
                                          for word in policy['semantic_tasks'][name]))
    return decoded


def prepare(args):
    import torch

    report = native.compare(args)
    require(not report['failures'], 'S-V1 screen')
    args.work.mkdir()
    questions(args.checkpoint, args.work)
    manifest = {}
    for stem, case, index, cells in (('square', '41x41-c3', 2, 4), ('logo', 'logo', 12, 512)):
        source = args.reference / (case + '.canonical.f32')
        (args.work / (stem + '.pixels')).write_bytes(source.read_bytes())
        for label, src in [('native', args.native / f'case-{index:02}-stage-27.f32'),
                           ('cpu', args.reference / (case + '-stage-27.f32'))]:
            x = torch.from_file(str(src), shared=False, size=cells*WIDTH, dtype=torch.float32)
            y = x.bfloat16().float()
            require(torch.isfinite(y).all().item(), 'nonfinite rounded features')
            (args.work / (stem + '.' + label)).write_bytes(y.numpy().astype('<f4').tobytes())
    for path in sorted(args.work.iterdir()):
        manifest[path.name] = digest(path)
    (args.work / 'inputs.json').write_text(json.dumps(dict(files=manifest,
        native=report['native_sha256'], cpu=report['cpu_sha256']), indent=2) + '\n')


def score(work, checkpoint):
    import numpy as np

    def read(name):
        path = work / (name + '.f32')
        require(path.stat().st_size == 4*STEPS*VOCAB, 'logit extent')
        data = np.fromfile(path, dtype='<f4').reshape(STEPS, VOCAB).astype(np.float64)
        require(np.isfinite(data).all(), 'nonfinite logits')
        return data

    require((work / 'exit-status').read_text() == '0\n', 'run or guard failure')
    require((work / 'complete').read_text() ==
            'S-V2 singleton exact replay 3/3, cancellation 3/3, text and cleanup passed\n',
            'incomplete run')
    inputs = json.loads((work / 'inputs.json').read_text())
    expected = {s + '.' + k for s in ('square', 'logo') for k in ('pixels', 'native', 'cpu')}
    expected.update(name + '.input' for name in QUESTIONS)
    require(set(inputs['files']) == expected and
            all(digest(work / k) == v for k, v in inputs['files'].items()), 'fixture drift')
    report = dict(answers=answers(work, checkpoint), inputs=inputs,
                  text_heads=read('text').argmax(axis=1).tolist(), cases={})
    for n in CASES:
        live, cpu = read(f'{n}-live'), read(f'{n}-cpu')
        delta = live - cpu
        report['cases'][n] = dict(live_heads=live.argmax(axis=1).tolist(),
                                  cpu_heads=cpu.argmax(axis=1).tolist(),
                                  matching_heads=int((live.argmax(axis=1) == cpu.argmax(axis=1)).sum()),
                                  max_abs=float(np.abs(delta).max()),
                                  rmse=float(np.sqrt((delta*delta).mean())))
    with (work / 'sensitivity.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(report['cases'], report['answers'])
    require(all(a['keywords'] and a['eos'] for a in report['answers'].values()),
            'review logo answers and termination')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    setup = sub.add_parser('prepare')
    for key in ('model-program', 'checkpoint', 'reference', 'native', 'work'):
        setup.add_argument('--' + key, type=Path, required=True)
    scoring = sub.add_parser('score')
    for key in ('work', 'checkpoint'):
        scoring.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args)
    else:
        score(args.work, args.checkpoint)
