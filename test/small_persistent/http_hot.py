# SPDX-License-Identifier: Apache-2.0
"""S-V7 fixed-capacity singleton controls. Launch only via qualify-vision.sh."""
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from http_transitions import (CHAT, EXPECTED, LOGO, PROBE, QUESTIONS, body, client, main,
                              matched_text, picture, require)
from retention_report import steps, attribute

TOPICS = ('volcanoes', 'medieval trade', 'database indexes', 'photosynthesis',
          'orchestral music', 'the history of navigation')
ARMS = ('logo', 'routes', 'unrelated')
RUNS = ('control1', 'candidate', 'control2')
HOT_RUNS = ('hot1', 'candidate', 'hot2')


def schedule():
    yield 'warm', 'probe', 32
    yield 'warm', 'probe', 32
    for i, order in enumerate(itertools.permutations(ARMS)):
        for arm in order:
            yield arm, 'probe', 32
            yield arm, 'routes' if arm == 'routes' else 'logo', 8
            yield arm, f'topic{i}' if arm == 'unrelated' else 'probe', 32


def sample(pid):
    def smi(query, fields):
        return subprocess.check_output(['nvidia-smi', '--query-' + query + '=' + fields,
                                        '--format=csv,noheader,nounits'], text=True, timeout=10).splitlines()

    devices = smi('gpu', 'uuid,memory.used,clocks.sm,power.limit,utilization.gpu,temperature.gpu')
    jobs = smi('compute-apps', 'gpu_uuid,pid')
    approved = {os.environ['GPU0'], os.environ['GPU1']}
    require(all(int(row.split(',')[1]) == pid for row in jobs if row.split(',')[0] in approved),
            'foreign process on reserved device')
    gpu = {k: list(map(float, rest)) for k, *rest in (row.split(',') for row in devices) if k in approved}
    require(len(gpu) == 2 and all(v[0] < 97000 and v[2] == 300 for v in gpu.values()), 'GPU budget or power')
    fields = {}
    for path in ('/proc/meminfo', f'/proc/{pid}/status'):
        for line in Path(path).read_text().splitlines():
            key, _, value = line.partition(':')
            if key in ('MemAvailable', 'SwapFree', 'VmRSS', 'VmLck', 'RssAnon', 'VmSwap'):
                fields[key] = int(value.split()[0])
    require(fields['MemAvailable'] > 16*1024**2 and fields['VmRSS'] < 410*1024**2
            and not fields['VmSwap'], 'host budget')
    return dict(time=time.time(), gpu=gpu, **fields)


@contextmanager
def watchdog(proc, out):
    stop = threading.Event()
    failures = []

    def watch():
        try:
            with (out/'resources.jsonl').open('x') as log:
                while not stop.is_set():
                    print(json.dumps(sample(proc.pid)), file=log, flush=True)
                    stop.wait(3)
        except Exception as error:
            failures.append(error)
            if proc.poll() is None:
                proc.terminate()  # Ask only this child to drain.
    thread = threading.Thread(target=watch)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        if failures:
            raise failures[0]


def exercise(call):
    def count(request):
        return call('/tokenize', request)['count']

    requests = dict(probe=PROBE, routes=matched_text(count, 540),
                    logo=picture(Path('logo-small.png'), LOGO, QUESTIONS['name']))
    for i, topic in enumerate(TOPICS):
        requests[f'topic{i}'] = body(f'Write a detailed five-paragraph essay about {topic}.')
    counts = {key: count(request) for key, request in requests.items()}
    require(counts['probe'] == 25 and counts['logo'] == counts['routes'] == 540, 'input drift')
    responses = []
    references = {}
    for arm, key, budget in schedule():
        print(arm, key, flush=True)
        result = call(CHAT, dict(requests[key], temperature=0, max_tokens=budget))
        choice = result['choices'][0]
        usage = result['usage']
        require((usage['prompt_tokens'], usage['completion_tokens']) == (counts[key], budget),
                'token budget mismatch')
        require(choice == references.setdefault(key, choice), 'response drift')
        if key == 'logo':
            require(choice['message']['content'].strip() == EXPECTED['name'], 'logo mismatch')
        responses.append((counts[key], choice))
    return responses


def signature(choice, group):
    # Fixed geometry exceeds Python's default decimal integer conversion limit.
    payload = [choice, [(hex(s[0]), s[-1]) for s in group]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def analyze(path, responses, plan=None):
    plan = list(schedule()) if plan is None else plan
    with path.open() as log:
        done = [r for r in (json.loads(line) for line in log if line.startswith('{'))
                if r.get('event') == 'finished']
    require(len(responses) == len(done) == len(plan), 'request count')
    entry = None
    samples = []
    with path.open() as log:
        stream = steps(log)
        for i, ((arm, key, m), (n, choice), row) in enumerate(zip(plan, responses, done)):
            require(row['cleanup_complete'] and row['outcome'] in ('completed', 'output_limit')
                    and (row['input_tokens'], row['output_tokens']) == (n, m), 'retirement')
            group = [next(stream, None) for _ in range(m)]
            require(None not in group and [s[2] for s in group] == [n]+[1]*(m-1), 'step count')
            phases, demand, live = attribute(group, entry)
            ids = [s[-1] for s in group]
            require(len(set(ids)) >= 3, 'degenerate output')
            samples.append(dict(arm=arm, key=key, n=n, m=m, signature=signature(choice, group),
                                needed=demand.bit_count(), retained=(demand & (entry or 0)).bit_count(),
                                run_ns=row['run_ns'], **phases))
            entry = live
        require(next(stream, None) is None, 'trailing trace')
    return samples


def run(server, model, directory, control, candidate, capped=None, *, study=None, candidate_policy='half-score'):
    root = Path(directory)
    reference = None
    order = RUNS if capped is None else ('hot1', *RUNS, 'hot2')
    if candidate is None:
        order = ('capture',)
    for name in order:
        out = root/name
        out.mkdir()
        provider, policy = control, 'default'
        if name.startswith('hot') or (name == 'candidate' and capped is None):
            provider, policy = candidate, candidate_policy
        elif name == 'candidate':
            provider, policy = capped, 'absent-cap-3'
        config = dict(name=name, provider=hashlib.sha256(Path(provider).read_bytes()).hexdigest(),
                      context=8704, policy=policy)
        (out/'config.json').write_text(json.dumps(config))
        responses = []

        def perform(port, key):
            call = client(port, key)
            if study is None:
                responses.extend(exercise(call))
            else:
                responses.extend(study.exercise(call, out))

        def validate(path):
            plan = study.plan(out) if study is not None else None
            rows = analyze(path, responses, plan)
            (out/'samples.json').write_text(json.dumps(rows, indent=2))

        main(server, provider, model, out, monitor=lambda p: watchdog(p, out), validate=validate,
             exercise=perform)
        rows = json.loads((out/'samples.json').read_text())
        signatures = [(r['n'], r['signature']) for r in rows]
        if reference is None:
            reference = signatures
        require(signatures == reference, 'cross-build routing or output drift')
        with (root/'ledger.jsonl').open('a') as ledger:
            print(json.dumps(dict(**config, finished=time.time(), requests=len(rows))), file=ledger)
        for gpu in (os.environ['GPU0'], os.environ['GPU1']):
            subprocess.run([sys.executable, '-B', 'tools/run_cuda_smoke.py',
                            os.environ['CUDA_ROOT'] + '/lib64', '/bin/true'], check=True,
                           env=dict(os.environ, INKLEBERRY_TEST_GPU_UUID=gpu, CUDA_VISIBLE_DEVICES=''))
    (root/'complete').touch(exist_ok=False)


if __name__ == '__main__':
    if sys.argv[-1] in ('--capture-charts', '--capture-short'):
        import http_holdout
        run(*sys.argv[1:-1], None, study=http_holdout if sys.argv[-1] == '--capture-charts' else None)
    else:
        run(*sys.argv[1:])
