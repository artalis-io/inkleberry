#!/usr/bin/env python3
"""Owned long-context HTTP qualification; real prefills, exact public-tokenizer counts.

No existing endpoint/service is modified. Reuses HTTP qualification telemetry,
source attestation and process containment. Prompts are synthetic, not customer data.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from model_release import digest
from process_tree import run
from qualification_source import verify
from qualify_http import Client, resource_sample, summary

ROOT = Path(__file__).resolve().parents[1]


def prompt(repeats, position, secret):
    before = int(repeats * position)
    return ('Find the value of RECORD_TARGET in the records below. All other records are filler.\n'
            + 'ordinary filler record.\n' * before
            + 'RECORD_TARGET=' + secret + '\n'
            + 'ordinary filler record.\n' * (repeats - before)
            + '\nReturn only the exact value of RECORD_TARGET, without quotes or explanation.')


def listening_port(line):
    value = json.loads(line)['port']
    if type(value) is not int or not 0 < value <= 65535:
        raise ValueError('Invalid listen notification')
    return value


def validate_response(status, headers, frames, streaming, expected_tokens, secret):
    if status != 200:
        raise ValueError('Ordinary generation failed: HTTP ' + str(status))
    if not headers.get('x-request-id'):
        raise ValueError('Missing correlation ID')
    if streaming:
        if not frames or frames[-1] != '[DONE]' or frames.count('[DONE]') != 1:
            raise ValueError('Incomplete streaming response')
        chunks = [json.loads(frame) for frame in frames[:-1]]
        if any('error' in chunk for chunk in chunks):
            raise ValueError('Streaming error')
        text = ''.join(choice.get('delta', {}).get('content', '')
                       for chunk in chunks for choice in chunk.get('choices', []))
        usage = [chunk['usage'] for chunk in chunks if chunk.get('usage')]
        finishes = [choice.get('finish_reason') for chunk in chunks
                    for choice in chunk.get('choices', []) if choice.get('finish_reason')]
        if len(usage) != 1 or finishes != ['stop']:
            raise ValueError('Invalid stream terminal or usage')
        usage = usage[0]
    else:
        value = json.loads(frames[0])
        choice = value['choices'][0]
        if choice['finish_reason'] != 'stop':
            raise ValueError('Generation did not finish normally')
        text, usage = choice['message']['content'], value['usage']
    if usage['prompt_tokens'] != expected_tokens or not usage['completion_tokens']:
        raise ValueError('Usage differs from exact public-tokenizer count')
    if text.strip() != secret:
        raise ValueError('Retrieval mismatch: ' + repr(text[:200]))
    return usage


def generate(client, text, expected_tokens, secret, stream, maximum=128):
    body = dict(model='inkling-mini', messages=[dict(role='user', content=text)],
                max_tokens=maximum, temperature=0, stream=stream)
    if stream:
        body['stream_options'] = dict(include_usage=True)
    started = time.monotonic_ns()
    c = client.open(body)
    first = None
    try:
        r = c.getresponse()
        headers = {k.lower(): v for k, v in r.getheaders()}
        if stream and r.status == 200:
            frames = []
            while True:
                line = r.readline()
                if not line:
                    break
                if line.startswith(b'data: '):
                    frame = line[6:].strip().decode()
                    frames.append(frame)
                    if frame != '[DONE]':
                        value = json.loads(frame)
                        if first is None and any(choice.get('delta', {}).get('content')
                                                 for choice in value.get('choices', [])):
                            first = time.monotonic_ns()
        else:
            frames = [r.read().decode()]
        ended = time.monotonic_ns()
        usage = validate_response(r.status, headers, frames, stream, expected_tokens, secret)
        return dict(request_id=headers['x-request-id'], stream=stream, usage=usage,
                    elapsed_ns=ended-started, first_visible_ns=None if first is None else first-started)
    finally:
        c.close()


def count(args, text):
    path = args.output/'count-input.txt'
    path.write_text(text)
    return int(subprocess.check_output([str(args.counter), str(args.model/'tokenizer.json'), str(path)],
                                       text=True, timeout=30).strip())


def calibrated(args, target, position, secret):
    # Count the exact final template, including special tokens and assistant prefix.
    repeats = max(1, target//5)
    for _ in range(8):
        text = prompt(repeats, position, secret)
        actual = count(args, text)
        if abs(actual-target) <= 8:
            return text, actual
        repeats = max(1, repeats + (target-actual)//5)
    raise ValueError('Prompt calibration did not converge')


def campaign(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu:
        raise ValueError('Native campaign requires the idle-GPU guard')
    source = verify(ROOT, args.source_revision, args.source_manifest)
    artifacts = {str(p): digest(p) for p in [args.server, args.provider, args.counter,
                  args.model/'tokenizer.json', args.model/'model-00001-of-00001.safetensors']}
    command = [str(args.server), str(args.model), str(args.provider), '0', 'ar']
    manifest = dict(format_version=1, source=source, artifacts=artifacts, command=command,
                    gpu=args.gpu, context_tokens=args.context_tokens, targets=args.targets,
                    repetitions=args.repetitions, positions=[.1,.5,.9], profile='ar', temperature=0,
                    max_tokens=128, cache_reuse='disabled', sampling_interval_seconds=.5)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    report = dict(passed=False, runs=[], samples=[], failures=[], server_loads=1)
    process = None
    completed = False
    stop = threading.Event()
    sampler = None
    drain = None
    key = secrets.token_hex(32)
    def sample():
        while not stop.wait(.5):
            try:
                report['samples'].append(resource_sample(process.pid, args.gpu))
            except Exception as error:
                report['failures'].append('Telemetry: '+str(error))
                return
    try:
        env = dict(os.environ, INKLEBERRY_API_KEY=key,
                   INKLEBERRY_SERVE_CONTEXT_TOKENS=str(args.context_tokens))
        # This receipt qualifies the ordinary text adapter, not alternate tool templates.
        env.pop('INKLEBERRY_SERVE_TOOLS', None)
        with (args.output/'server.stderr.log').open('x') as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
            if not select.select([process.stdout], [], [], 180)[0]:
                raise ValueError('Server did not start')
            line = process.stdout.readline().strip()
            port = listening_port(line)
            def discard():
                for _ in process.stdout:
                    pass
            drain = threading.Thread(target=discard)
            drain.start()
            client = Client(port, key)
            sampler = threading.Thread(target=sample)
            sampler.start()
            client.idle()
            # Warm-up is retained separately from measured retrieval repetitions.
            warm = 'Return only 4.'
            report['warmup'] = generate(client, warm, count(args, warm), '4', True)
            for target in args.targets:
                for position in [.1, .5, .9]:
                    secret = 'cobalt-river-4371'
                    text, actual = calibrated(args, target, position, secret)
                    prompt_path = args.output/f'prompt-{target}-{position}.txt'
                    prompt_path.write_text(text)
                    for repetition in range(args.repetitions):
                        record = dict(target_tokens=target, prompt_tokens=actual, position=position,
                                      repetition=repetition, prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
                        before = client.idle()
                        try:
                            record.update(generate(client, text, actual, secret, bool(repetition % 2)))
                            record['passed'] = True
                        except Exception as error:
                            record.update(passed=False, failure=str(error))
                            report['failures'].append(str(error))
                        after = client.idle()
                        decode = after['ifn_serving_decode_seconds_total']-before['ifn_serving_decode_seconds_total']
                        record['decode_seconds'] = decode if decode > 0 else None
                        report['runs'].append(record)
                        (args.output/'progress.json').write_text(json.dumps(report, indent=2)+'\n')
            text = 'Return only 4.'
            actual = count(args, text)
            report['exact_boundary'] = generate(client, text, actual, '4', True, args.context_tokens-actual)
            report['rejections'] = []
            for stream in [False, True]:
                for maximum in [args.context_tokens-actual+1, args.context_tokens, 2**64-1]:
                    before = client.idle()
                    status, raw = client.read(dict(model='inkling-mini', messages=[dict(role='user',content=text)],
                                                  max_tokens=maximum, stream=stream))
                    if status != 400 or json.loads(raw)['error']['code'] != 'context_length_exceeded':
                        raise ValueError('Expected non-retryable context rejection')
                    after = client.idle()
                    for metric in ['ifn_serving_run_seconds_count','ifn_serving_generated_tokens_total','ifn_serving_input_tokens_total']:
                        if after[metric] != before[metric]:
                            raise ValueError('Rejected request executed: '+metric)
                    report['rejections'].append(dict(stream=stream,max_tokens=maximum,status=status))
            # Interrupt a real large-context request after worker activation. HTTP alone
            # cannot prove whether native execution is still in prefill; report that limit.
            text, _ = calibrated(args, max(args.targets), .5, 'cobalt-river-4371')
            before_cancel = client.idle()
            c = client.open(dict(model='inkling-mini',messages=[dict(role='user',content=text)],max_tokens=128,stream=True))
            try:
                client.wait(lambda m: m['ifn_serving_active_jobs'] == 1)
                c.sock.shutdown(socket.SHUT_RDWR)
            finally:
                c.close()
            m = client.idle()
            outcome='ifn_serving_jobs_total{outcome=\"cancelled\"}'
            if m[outcome] != before_cancel[outcome]+1:
                raise ValueError('Large-context request did not retire as cancelled')
            report['cancellation'] = dict(native_phase='unobserved', metrics=m)
            report['recovery'] = generate(client, warm, count(args, warm), '4', True)
            # Stop telemetry while its owned process still exists. Hash verification
            # after exit can take seconds; that must not look like a lost worker.
            stop.set()
            sampler.join(timeout=20)
            if sampler.is_alive():
                raise ValueError('Telemetry thread did not stop before shutdown')
            process.send_signal(signal.SIGTERM)
            if process.wait(timeout=40) != 0:
                raise ValueError('Server shutdown failed')
            for path, identity in artifacts.items():
                if digest(Path(path)) != identity:
                    raise ValueError('Qualification input changed')
            completed = True
    except BaseException as error:
        report['failures'].append(str(error))
        raise
    finally:
        stop.set()
        if sampler:
            sampler.join(timeout=20)
            if sampler.is_alive():
                report['failures'].append('Telemetry thread did not stop')
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        if drain:
            drain.join(timeout=5)
        if process and process.stdout:
            process.stdout.close()
        report['exit_status'] = None if process is None else process.returncode
        report['passed'] = completed and not report['failures'] and report['exit_status'] == 0
        for target in args.targets:
            for position in [.1,.5,.9]:
                for stream in [False,True]:
                    measured=[r['elapsed_ns'] for r in report['runs'] if r['target_tokens']==target
                              and r['position']==position and r.get('stream')==stream and r.get('passed')]
                    report.setdefault('latency_ns', {})[f'{target}/{position}/{stream}']=summary(measured)
        (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    if not report['passed']:
        raise ValueError('Long-context qualification failed; evidence preserved')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['server','provider','counter','model','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--source-manifest',type=Path)
    p.add_argument('--gpu',required=True)
    p.add_argument('--context-tokens',type=int,default=65536)
    p.add_argument('--targets',type=int,nargs='+',default=[512,2048,8192,16384,32768])
    p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--timeout-seconds',type=int,default=1800)
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 256 <= args.context_tokens <= 1048576 or not 1 <= args.repetitions <= 20 or not 60 <= args.timeout_seconds <= 14400:
        p.error('Invalid qualification limits')
    if not args.targets or any(t < 256 or t+128 > args.context_tokens for t in args.targets):
        p.error('Targets must leave room for 128 output tokens')
    for name in ['server','provider','counter','model']:
        setattr(args,name,getattr(args,name).resolve(strict=True))
    args.output = args.output.resolve()
    if args.child:
        campaign(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable,str(ROOT/'tools/run_cuda_smoke.py'),str(args.provider.parent),
               sys.executable,str(Path(__file__).resolve()),'--child',*sys.argv[1:]]
    env = dict(os.environ,INKLEBERRY_TEST_GPU_UUID=args.gpu,
               INKLEBERRY_TEST_TIMEOUT_SECONDS=str(args.timeout_seconds),INKLEBERRY_TEST_LONG_RUN='1')
    (args.output/'command.json').write_text(json.dumps(command)+'\n')
    result = run(command,env=env,timeout=args.timeout_seconds+30)
    if result.returncode:
        receipt = args.output/'summary.json'
        if not receipt.exists():
            receipt.write_text(json.dumps(dict(passed=False, failures=[
                'Guarded qualification exited '+str(result.returncode)]), indent=2)+'\n')
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
