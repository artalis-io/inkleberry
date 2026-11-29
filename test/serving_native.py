#!/usr/bin/env python3
"""Opt-in real-provider HTTP smoke. Run only inside the idle-GPU guard.

Artifacts/hashes are external. This checks transport parity, not model quality,
performance, long context or general OpenAI harness compatibility.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import select
import secrets
import signal
import socket
import struct
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True)
    parser.add_argument('--provider', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--profile', choices=['ar', 'fixed', 'adaptive'], default='ar')
    parser.add_argument('--direct', help='Optional examples/generate.c binary (AR only)')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-'):
        parser.error('Run through tools/run_cuda_smoke.py with an approved idle GPU')
    prompt = 'What is 7 + 5? Answer with digits only.'
    reference = None
    if args.direct:
        if args.profile != 'ar':
            parser.error('The direct example uses default AR configuration')
        reference = subprocess.check_output([args.direct, args.model, prompt], text=True, timeout=180)
    key = secrets.token_hex(32)  # Ephemeral fixture credential; never logged or persisted.
    started = time.monotonic()
    server = subprocess.Popen([args.server, args.model, args.provider, '0', args.profile],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=dict(os.environ, INKLEBERRY_API_KEY=key))
    report = dict(profile=args.profile, checks=[], direct_compared=reference is not None)
    try:
        assert select.select([server.stdout], [], [], 180)[0], 'No listening event'
        port = json.loads(server.stdout.readline())['port']
        headers = {'Content-Type': 'application/json'}
        if key: headers['Authorization'] = 'Bearer ' + key

        def chat(stream=False):
            return dict(model='inkling-mini', messages=[dict(role='user', content=prompt)],
                        max_tokens=128, stream=stream,
                        **(dict(stream_options=dict(include_usage=True)) if stream else {}))

        def request(body=None, path='/v1/chat/completions'):
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
            connection.request('GET' if body is None else 'POST', path,
                               None if body is None else json.dumps(body), headers)
            response = connection.getresponse()
            data = response.read()
            assert response.status == 200, (response.status, data)
            connection.close()
            return data

        assert json.loads(request(path='/health/ready'))['status'] == 'ready'
        report['checks'].append('ready_after_native_prepare')
        collected = json.loads(request(chat()))
        answer = collected['choices'][0]['message']['content']
        assert answer.strip() == '12', answer
        if reference is not None: assert answer == reference, (answer, reference)
        frames = [line[6:] for line in request(chat(True)).decode().splitlines()
                  if line.startswith('data: ')]
        assert frames.count('[DONE]') == 1 and frames[-1] == '[DONE]'
        chunks = [json.loads(frame) for frame in frames[:-1]]
        streamed = ''.join(chunk['choices'][0]['delta'].get('content', '')
                           for chunk in chunks if chunk['choices'])
        assert streamed == answer, (streamed, answer)
        assert sum(bool(chunk['choices'] and chunk['choices'][0]['finish_reason']) for chunk in chunks) == 1
        assert chunks[-1]['usage'] == collected['usage']
        report['checks'].append('collected_streamed_content_finish_usage_parity')
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(lambda _: json.loads(request(chat())), range(2)))
        assert all(item['choices'][0]['message']['content'] == answer for item in answers)
        report['checks'].append('two_clients_serialized_without_corruption')
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
        value = chat(True)
        value['messages'][0]['content'] = 'Write a long numbered list of cities.'
        value['max_tokens'] = 4096
        connection.request('POST', '/v1/chat/completions', json.dumps(value), headers)
        response = connection.getresponse()
        assert response.status == 200
        assert response.readline().startswith(b'data: ')
        # Close the owned live socket with RST during native generation.
        sock = connection.sock
        assert sock is not None
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        sock.shutdown(socket.SHUT_RDWR)
        response.close()
        connection.close()
        recovered = json.loads(request(chat()))
        assert recovered['choices'][0]['message']['content'] == answer
        report['checks'].append('disconnect_then_native_session_reuse')
        try:
            from openai import OpenAI
        except ImportError:
            report['external_openai_client'] = 'not installed / not executed'
        else:
            with OpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key=key or 'unused') as client:
                result = client.chat.completions.create(**chat())
                assert result.choices[0].message.content == answer
                result = client.chat.completions.create(**chat(True))
                assert ''.join(c.choices[0].delta.content or '' for c in result if c.choices) == answer
            report['external_openai_client'] = 'collected and streamed passed'
        server.send_signal(signal.SIGTERM)
        _, errors = server.communicate(timeout=45)
        assert server.returncode == 0, errors[-2000:]
        report['checks'].append('clean_worker_provider_shutdown')
        report['seconds'] = round(time.monotonic() - started, 3)
        report['status'] = 'passed'
    finally:
        if server.poll() is None:
            server.kill()
        server.communicate(timeout=15)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
