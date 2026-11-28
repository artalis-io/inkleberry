#!/usr/bin/env python3
"""Explicit guarded tool-use regressions; no other evaluation is imported."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from client import Client
from protocol import Conversation, parse_turn, unique

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REQUIRED_CASES = {'multiply': 1, 'signed-expression': 1, 'two-independent-calls': 2,
                  'dependent-calls': 2, 'alpha-identity': 1, 'beta-identity': 1}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_cases(data):
    cases = json.loads(data, object_pairs_hook=unique)
    if type(cases) is not list or len(cases) != len(REQUIRED_CASES):
        raise ValueError('Incomplete tool-use case inventory')
    seen = set()
    for case in cases:
        if type(case) is not dict or set(case) != {'id', 'scope', 'prompt', 'expected', 'minimum_calls'}:
            raise ValueError('Invalid tool-use case schema')
        identity = case['id']
        if type(identity) is not str or identity not in REQUIRED_CASES or identity in seen:
            raise ValueError('Unknown or duplicate tool-use case')
        seen.add(identity)
        if (type(case['scope']) is not str or not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', case['scope']) or
                type(case['prompt']) is not str or not 0 < len(case['prompt'].encode('utf-8')) <= 131072 or
                type(case['minimum_calls']) is not int or not REQUIRED_CASES[identity] <= case['minimum_calls'] <= 16):
            raise ValueError('Invalid tool-use case fields or required coverage')
        expected = case['expected']
        if type(expected) is int and abs(expected) <= 10**18:
            continue
        if (type(expected) is not dict or not expected or
                any(type(k) is not str or not k or type(v) not in (int, str) or
                    (type(v) is int and abs(v) > 10**18) for k, v in expected.items())):
            raise ValueError('Invalid tool-use expected answer')
    if len({case['scope'] for case in cases}) < 2:
        raise ValueError('Isolation coverage requires distinct scopes')
    return cases


def suite_hashes():
    return {str(p.relative_to(HERE)): sha(p) for p in HERE.rglob('*') if p.is_file()
            and not {'build', '__pycache__'} & set(p.relative_to(HERE).parts)}


def verify_evidence(manifest, worker, provider, model):
    if (sha(provider) != manifest['provider_sha256'] or sha(worker) != manifest['worker_sha256'] or
            suite_hashes() != manifest['suite_sha256'] or
            {name: sha(model/name) for name in manifest['model_sha256']} != manifest['model_sha256']):
        raise RuntimeError('Suite, cases, model or installed artifacts changed during evaluation')


def normal(row):
    if (any(type(row.get(k)) is not int for k in ('status', 'run_status', 'finish')) or
            row.get('status') != 0 or row.get('run_status') != 0 or row.get('finish') != 1 or
            type(row.get('generated_tokens')) is not int or
            not 0 < row['generated_tokens'] <= 2048 or
            type(row.get('reused_tokens')) is not int or row['reused_tokens'] < 0 or
            not isinstance(row.get('tokens'), list) or len(row['tokens']) != row['generated_tokens'] or
            any(type(t) is not int or not 0 <= t < 200058 for t in row['tokens'])):
        raise RuntimeError('Unexpected native error or incomplete generation')


def matches(text, expected):
    if type(expected) is int:
        return bool(re.fullmatch(r'[+-]?[0-9]+', text.strip())) and int(text.strip()) == expected
    try:
        value = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return False
    return (type(value) is dict and value.keys() == expected.keys() and
            all(type(value[k]) is type(v) and value[k] == v for k, v in expected.items()))


def execute(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != a.gpu:
        raise ValueError('Run only through UUID idle guard')
    if a.output.resolve().is_relative_to(ROOT):
        raise ValueError('Evidence must remain outside checkout')
    case_bytes = (HERE/'cases.json').read_bytes()
    cases = load_cases(case_bytes)  # Admit and freeze before creating a worker.
    a.output.mkdir(parents=True, exist_ok=False)
    provider = a.sdk / 'lib/libinkleberry_backend.so.1'
    linked = subprocess.check_output(['ldd', str(a.worker)], text=True)
    if str(provider.resolve()) not in linked and str(provider) not in linked:
        raise ValueError('Worker does not resolve specified installed provider')
    source = suite_hashes()
    if source.get('cases.json') != hashlib.sha256(case_bytes).hexdigest():
        raise ValueError('Cases changed while freezing inputs')
    manifest = dict(kind='tool-use-regression-not-held-out', gpu=a.gpu, engine_revision=a.engine_revision,
        source_association='Operator-attested source; actual installed artifacts separately hashed.',
        worker_sha256=sha(a.worker), provider_sha256=sha(provider),
        model_sha256={name: sha(a.model / name) for name in ('tokenizer.json', 'model-00001-of-00001.safetensors', 'mtp.safetensors')},
        suite_sha256=source,
        profile=dict(weight='nvfp4-mtp', execution='fp8-graph', context=32768, output=2048,
                     temperature=0, top_p=0.95, top_k=0, seed=42, draft_tokens=7,
                     adaptive=True, prompt_lookup=True, threshold=0.8, thinking_effort_requested=0,
                     history='exact raw turns; optional model reasoning retained as non-executable data'))
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (a.output/'frozen-cases.json').write_bytes(case_bytes)
    report = dict(execution_complete=False, cases=[], safety_checks=[], model_passed=False)
    client = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Tool regression interrupted')
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        with (a.output/'worker.stderr').open('x') as stderr, (a.output/'turns.jsonl').open('x') as log:
            client = Client(a.worker, a.model, stderr)
            last_scope = None
            def generate(conversation, cancel_after=0):
                nonlocal last_scope
                row = client.generate(conversation.history, conversation.scope, cancel_after)
                log.write(json.dumps(dict(scope=conversation.scope.decode(), prompt_tokens=conversation.history,
                                          cancellation=cancel_after, receipt=row))+'\n'); log.flush()
                if last_scope != conversation.scope and row.get('reused_tokens') != 0:
                    raise RuntimeError('Forbidden cross-scope cache reuse')
                last_scope = conversation.scope
                return row
            probe = Conversation(client, 'Return only READY. Do not call any tool.', b'tool-eval/probe')
            baseline = generate(probe)
            normal(baseline)
            if parse_turn(baseline['tokens'], client.decode)['final'] != 'READY':
                raise RuntimeError('Clean-session probe did not return READY')
            for cancellation in (-1, 1):
                c = Conversation(client, 'Use calculator for 17*29.', b'tool-eval/cancel')
                row = generate(c, cancellation)
                if row.get('finish') != 5 or row.get('status') not in (0, 11) or row.get('run_status') not in (0, 11):
                    raise RuntimeError('Cancellation contract failed')
                if cancellation == -1 and row['tokens']:
                    raise RuntimeError('Pre-cancelled request emitted tokens')
                recovered = generate(probe)
                normal(recovered)
                if recovered['tokens'] != baseline['tokens']:
                    raise RuntimeError('Post-cancellation probe changed')
                report['safety_checks'].append(dict(check='pre-run-cancel' if cancellation == -1 else 'decode-cancel', passed=True))
            for case in cases:
                c = Conversation(client, case['prompt'], ('tool-eval/'+case['scope']).encode())
                outcome = dict(id=case['id'], passed=False, reason=None)
                try:
                    final = None
                    while final is None:
                        if c.turns >= 4:
                            raise ValueError('Model exceeded tool round budget')
                        row = generate(c)
                        normal(row)
                        final = c.accept(row['tokens'])
                    outcome.update(passed=matches(final, case['expected']) and len(c.calls) >= case['minimum_calls'],
                                   final=final, calls=c.calls, turns=c.turns)
                    if not outcome['passed']:
                        outcome['reason'] = 'Incorrect final answer or insufficient valid tool calls'
                except ValueError as error:
                    outcome.update(reason=str(error), calls=c.calls)
                report['cases'].append(outcome)
                log.write(json.dumps(dict(case=case['id'], outcome=outcome))+'\n'); log.flush()
                recovered = generate(probe)
                normal(recovered)
                if recovered['tokens'] != baseline['tokens']:
                    raise RuntimeError('Post-tool request probe changed')
            report['safety_checks'].append(dict(check='interleaved-scope-and-probe-isolation', passed=True))
            client.close(); client = None
        verify_evidence(manifest, a.worker, provider, a.model)
        report.update(execution_complete=True, total=len(report['cases']),
                      passed=sum(c['passed'] for c in report['cases']))
        report['model_passed'] = report['passed'] == report['total'] == len(cases)
    except (Exception, KeyboardInterrupt) as error:
        report['failure'] = str(error)
        raise
    finally:
        try:
            if client is not None:
                client.abort()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return 0 if report['model_passed'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('worker', 'model', 'sdk', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--engine-revision', required=True)
    p.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', a.engine_revision):
        raise ValueError('Full source revision required')
    if a.execute:
        return execute(a)
    env = dict(os.environ, INKLEBERRY_TEST_GPU_UUID=a.gpu, INKLEBERRY_TEST_TIMEOUT_SECONDS='600')
    sys.path.insert(0, str(ROOT/'tools'))
    from process_tree import run
    command = [sys.executable, str(ROOT/'tools/run_cuda_smoke.py'), '/usr/local/cuda/lib64',
               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--execute']
    return run(command, env=env, timeout=630).returncode


if __name__ == '__main__':
    raise SystemExit(main())
