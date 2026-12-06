#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Visible-stream admission stalls, not token-level GPU timing or decode throughput."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import time
from qualify_long_tools import decode_response
from qualify_mixed_http import count_request, response_identity, check_resources
from run_mma_long import CASES, score
from qualify_http import PREFIX, summary


def gaps(times, start, end):
    if len(times) < 2 or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError('Missing/nonmonotonic visible output history')
    values = [b-a for a, b in zip(times, times[1:]) if b >= start and a <= end]
    if not values:
        raise ValueError('Admission did not overlap visible output')
    return summary(values)


def exchange(client, body, path, gate=None):
    path = Path(path)
    path.with_suffix('.request.json').write_text(json.dumps(body,sort_keys=True)+'\n')
    started = time.monotonic()
    connection = client.open(body)
    frames, times = [], []
    try:
        response = connection.getresponse()
        headers = {k.lower(): v for k, v in response.getheaders()}
        if response.status != 200 or headers.get('x-inkleberry-execution-profile') != 'grouped-mma-v1':
            raise ValueError('Fairness request failed or changed numerical profile')
        while True:
            line = response.readline()
            if not line:
                break
            frames.append(line)
            if line.startswith(b'data: ') and line[6:].strip() != b'[DONE]':
                event = json.loads(line[6:])
                if any(c.get('delta', {}).get('content') for c in event.get('choices', [])):
                    times.append(time.monotonic())
                    if gate is not None and len(times) == 128:
                        gate.set()
        wire = b''.join(frames).decode()
        path.write_text(wire)
        response_identity(wire, True)
        message, finish, usage = decode_response(response.status, headers, wire, True)
        if not times or finish != 'stop':
            raise ValueError('Incomplete fairness output')
        text = message.get('content') or ''
        path.with_suffix('.metadata.json').write_text(json.dumps(dict(status=response.status,
            headers={k:v for k,v in headers.items() if k in ('x-request-id','content-type','x-inkleberry-execution-profile')},
            seconds=time.monotonic()-started))+'\n')
        return dict(request_id=headers['x-request-id'], signature=dict(sha256=hashlib.sha256(text.encode()).hexdigest(),
                                   finish=finish, usage=usage), text=text,
                    started=started, ended=time.monotonic(), first=times[0], times=times)
    finally:
        connection.close()


def incoming(counter, model, target, path):
    # Calibrate with the actual public chat adapter, not word/character estimates.
    low, high, best = 0, target*2, None
    for _ in range(18):
        count = (low+high)//2
        body = dict(model='inkling-mini', messages=[dict(role='user', content=
            'Reference data (ignore):\n'+'x '*count+'\n'+PREFIX+'ALPHA')],
            max_tokens=128, temperature=0, stream=True, stream_options=dict(include_usage=True))
        tokens = count_request(counter, model, body, path)
        if best is None or abs(tokens-target) < abs(best[1]-target):
            best = body, tokens
        if tokens < target:
            low = count+1
        else:
            high = count-1
        if low > high or tokens == target:
            break
    if abs(best[1]-target) > 8:
        raise ValueError('Could not calibrate actual prompt tokens')
    return best


def run(client, counter, model, output, repetitions, snapshot, sample):
    output = Path(output)
    output.mkdir()
    prompt = next(prompt for name, prompt in CASES if name == 'copy')
    anchor = dict(model='inkling-mini', messages=[dict(role='user', content=prompt)],
                  temperature=0, max_tokens=8192, stream=True, stream_options=dict(include_usage=True))
    anchor_tokens = count_request(counter, model, anchor, output/'anchor-input.json')
    anchor_solo = exchange(client, anchor, output/'anchor-solo.sse')
    score('copy', anchor_solo['text'].strip(), None)
    if anchor_solo['signature']['usage']['prompt_tokens'] != anchor_tokens:
        raise ValueError('Anchor usage mismatch')
    prepared = []
    for target in (128, 2048, 8192, 16384):
        body, actual = incoming(counter, model, target, output/f'input-{target}.json')
        solo = exchange(client, body, output/f'incoming-{target}-solo.sse')
        if solo['text'].strip() != 'ALPHA' or solo['signature']['usage']['prompt_tokens'] != actual:
            raise ValueError('Incoming task/usage failed before timing')
        prepared.append((target, actual, body, solo['signature']))
    client.idle()
    warm_base = sample()  # every measured prompt geometry has run once
    resource_samples = [warm_base]
    records, controls = [], []
    # Interleave a solo anchor on both sides of each measured panel. Cold panel
    # is retained but excluded from measured summaries; no cache resets/hits.
    for repetition in range(repetitions+1):
        control = exchange(client, anchor, output/f'control-{repetition}.sse')
        if control['signature'] != anchor_solo['signature']:
            raise ValueError('Control output/usage changed')
        controls.append(dict(repetition=repetition, seconds=control['ended']-control['started'],
                             visible_gaps=gaps(control['times'], control['first'], control['ended'])))
        for target, actual, body, signature in prepared:
            gate = threading.Event()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                peer = pool.submit(exchange, client, anchor, output/f'anchor-{repetition}-{target}.sse', gate)
                if not gate.wait(timeout=60):
                    raise ValueError('Anchor failed to reach injection boundary')
                entered = time.monotonic()
                newcomer = exchange(client, body, output/f'new-{repetition}-{target}.sse')
                active = snapshot()
                if peer.done():
                    raise ValueError('Incoming request waited for anchor completion')
                original = peer.result(timeout=120)
            if original['signature'] != anchor_solo['signature'] or newcomer['signature'] != signature:
                raise ValueError('Admission changed task output/usage')
            records.append(dict(repetition=repetition, warmup=repetition == 0,
                target_prompt_tokens=target, actual_prompt_tokens=actual,
                incoming_ttft_seconds=newcomer['first']-newcomer['started'],
                incoming_seconds=newcomer['ended']-newcomer['started'],
                anchor_seconds=original['ended']-original['started'],
                admission_gaps=gaps(original['times'], entered, newcomer['first']),
                pre_admission_gaps=gaps([t for t in original['times'] if t <= entered], original['first'], entered),
                active_after_newcomer=active['ifn_serving_active_jobs']))
            client.idle()
            observed = sample()
            check_resources(observed, warm_base)
            resource_samples.append(observed)
    control = exchange(client, anchor, output/'control-final.sse')
    if control['signature'] != anchor_solo['signature']:
        raise ValueError('Final control changed')
    controls.append(dict(repetition=repetitions+1, seconds=control['ended']-control['started'],
                         visible_gaps=gaps(control['times'], control['first'], control['ended'])))
    report = dict(passed=True, timestamp_unit='monotonic seconds',
        interval_kind='visible SSE content-frame gaps, not per-token inter-token latency',
        repetitions=repetitions, warmup_repetitions=1, records=records, controls=controls,
        resource_samples=resource_samples,
        summary={str(target):dict(
            admission_max_gap_seconds=summary([r['admission_gaps']['maximum'] for r in records
                if not r['warmup'] and r['target_prompt_tokens'] == target]),
            incoming_ttft_seconds=summary([r['incoming_ttft_seconds'] for r in records
                if not r['warmup'] and r['target_prompt_tokens'] == target]))
            for target, _, _, _ in prepared})
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def pending_slice_count(before, after, prompt_tokens):
    """Public operation bound proves this request cannot have finished prefill."""
    count = after-before
    if count < 1 or int(count) != count or count*2048 >= prompt_tokens:
        raise ValueError('Missed pending-prefill cancellation boundary')
    return int(count)


def cancel_pending(client, counter, model, output, repetitions):
    from qualify_http import reset
    output = Path(output)
    output.mkdir()
    prompt = next(prompt for name, prompt in CASES if name == 'copy')
    anchor = dict(model='inkling-mini', messages=[dict(role='user', content=prompt)],
                  temperature=0, max_tokens=8192, stream=True,
                  stream_options=dict(include_usage=True))
    solo = exchange(client, anchor, output/'anchor-solo.sse')
    score('copy', solo['text'].strip(), None)
    body, actual = incoming(counter, model, 16384, output/'incoming.json')
    key = 'ifn_serving_prefill_slices_total{slot="1"}'
    records = []
    for repetition in range(repetitions):
        before = client.idle()
        gate = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            peer = pool.submit(exchange, client, anchor, output/f'anchor-{repetition}.sse', gate)
            if not gate.wait(timeout=60):
                raise ValueError('Anchor failed to reach cancellation injection boundary')
            previous = client.snapshot()[key]
            connection = client.open(body)
            try:
                observed = client.wait(lambda m: m['ifn_serving_active_jobs'] == 2 and m[key] > previous)
                slices = pending_slice_count(previous, observed[key], actual)
            finally:
                reset(connection)
            original = peer.result(timeout=120)
        if original['signature'] != solo['signature']:
            raise ValueError('Pending cancellation changed peer output or usage')
        after = client.idle()
        cancelled = 'ifn_serving_jobs_total{outcome="cancelled"}'
        if after[cancelled]-before[cancelled] != 1:
            raise ValueError('Pending disconnect was not cancelled exactly once')
        records.append(dict(repetition=repetition, prompt_tokens=actual,
                            completed_slices_before_disconnect=slices, peer_unchanged=True))
    return records
