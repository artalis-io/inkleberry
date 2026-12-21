# SPDX-License-Identifier: Apache-2.0
"""Run the experimental Small provider through the real loopback HTTP scheduler."""

import hashlib
import http.client
import itertools
import json
import os
import re
import secrets
import select
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


COUNTERS = (
    "ifn_serving_jobs_admitted_total",
    "ifn_serving_jobs_retired_total",
    'ifn_serving_jobs_total{outcome="cancelled"}',
    'ifn_serving_refill_admissions_total{slot="0"}',
    'ifn_serving_refill_admissions_total{slot="1"}',
)


def cancellation_ms(before, after, observed_ms):
    count = "ifn_http_disconnect_retirements_total"
    ns = "ifn_http_disconnect_retirement_nanoseconds_total"
    check(after[count] - before[count] == 1, "missing retirement timestamp")
    duration = (after[ns] - before[ns]) / 1e6
    check(0 <= duration <= observed_ms + 0.01, "invalid retirement timing")
    return round(duration, 3)


def qualify(
    port, key, mixed, pid, offsets=None, references=None, backend=None, sample=None
):
    def send(path, data, auth=True):
        private = backend and path == "/metrics"
        client = http.client.HTTPConnection(
            "127.0.0.1", backend if private else port, timeout=120
        )
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if auth and not private:
            headers["Authorization"] = "Bearer " + key
        client.request(
            "POST" if data else "GET", path, json.dumps(data) if data else None, headers
        )
        return client

    def request(path, data=None, auth=True, expected=200):
        client = send(path, data, auth)
        response = client.getresponse()
        check(response.status == (expected if auth else 401), (path, response.status))
        if data and auth and expected == 200:
            check(
                response.getheader("X-Inkleberry-Execution-Profile")
                == "small-bf16-nvfp4x4-review-v1",
                "unexpected arithmetic profile",
            )
        return response

    def metrics():
        with request("/metrics") as response:
            values = {
                k: float(v)
                for k, v in (
                    line.split()
                    for line in response.read().decode().splitlines()
                    if line.startswith(("ifn_serving_", "ifn_http_"))
                    and len(line.split()) == 2
                )
            }

        # Only cycle-local assertions use deltas. Drops stay process-wide.
        if offsets is not None:
            for name in COUNTERS:
                values[name] -= offsets[name]
        return values

    def retired(count):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            values = metrics()
            if values["ifn_serving_jobs_retired_total"] == count:
                return values
            time.sleep(0.1)
        raise RuntimeError(f"expected {count} retirements")

    def drained(target):
        deadline = time.monotonic() + 10
        while True:
            final = retired(target)
            if not any(
                final["ifn_" + name]
                for name in (
                    "http_retained_responses",
                    "serving_retained_jobs",
                    "serving_active_jobs",
                    "serving_queued_jobs",
                )
            ):
                break
            check(time.monotonic() < deadline, "retained work after final replay")
            time.sleep(0.05)
        check(
            final["ifn_serving_ready"]
            and final["ifn_serving_jobs_admitted_total"] == target
            and not final["ifn_http_observation_dropped_total"],
            "incomplete cleanup",
        )

        return final

    path = "/v1/chat/completions"

    def chat(text, limit):
        return {
            "model": "inkling-small",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": limit,
            "temperature": 0,
        }

    short = chat("Say exactly: Hello from Budapest!", 48)
    long = chat("padding " * 7000 + "Repeat exactly: Vienna", 32)
    stream = dict(
        chat("List integers from 1 to 1000 in order, one per line.", 256),
        stream=True,
        stream_options={"include_usage": True},
    )

    def regular(body):
        with request(path, body) as response:
            answer = json.load(response)
        choice = answer["choices"][0]
        msg = choice["message"]
        check(choice["finish_reason"] in ("stop", "length"), "unfinished response")
        check(msg.get("content") or msg.get("reasoning_content"), "empty response")
        check(
            0 < answer["usage"]["completion_tokens"] <= body["max_tokens"],
            "invalid usage",
        )
        result = msg, answer["usage"], choice["finish_reason"]
        if references is not None:
            check(
                references.setdefault(json.dumps(body, sort_keys=True), result)
                == result,
                "cross-cycle replay mismatch",
            )
        return result

    def events(response):
        for line in response:
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return
                yield json.loads(payload)
        raise RuntimeError("missing SSE terminator")

    def text(event):
        if not event.get("choices"):
            return ""
        delta = event["choices"][0].get("delta", {})
        return delta.get("content") or delta.get("reasoning_content") or ""

    with request(path, short, auth=False):
        pass
    check(metrics()["ifn_serving_jobs_admitted_total"] == 0, "unauthorized admission")
    replay = regular(short)
    check("Hello from Budapest" in replay[0]["content"], "unexpected chat answer")
    retired(1)
    times = []
    usage = finish = future = None
    with ThreadPoolExecutor(1) as pool, request(path, stream) as response:
        for event in events(response):
            if text(event):
                times.append(time.monotonic())
                if future is None:
                    future = pool.submit(regular, long)
            if event.get("usage"):
                usage = event["usage"]
            if event["choices"]:
                finish = event["choices"][0].get("finish_reason") or finish
        check(
            future and len(times) > 2 and finish in ("length", "stop"), "incomplete SSE"
        )
        check(usage and usage["completion_tokens"] > 0, "missing SSE usage")
        replacement = future.result()
        check(replacement[1]["prompt_tokens"] >= 7000, "short replacement")
    values = retired(3)
    check(
        values['ifn_serving_refill_admissions_total{slot="1"}'] == 1, "no live refill"
    )
    check(regular(long) == replacement, "replacement replay mismatch")
    retired(4)
    with request(path, stream) as response:
        check(
            any(text(event) for event in events(response)),
            "no SSE content before disconnect",
        )
    values = retired(5)
    check(values['ifn_serving_jobs_total{outcome="cancelled"}'] == 1, "disconnect")
    check(regular(short) == replay, "post-disconnect replay mismatch")
    values = retired(6)
    check(values["ifn_serving_jobs_admitted_total"] == 6, "unexpected admissions")
    print(
        json.dumps(
            {
                "retired": 6,
                "refill": 1,
                "disconnected": 1,
                "stream": usage,
                "replacement": replacement[1],
                "max_text_gap_ms": round(
                    max(b - a for a, b in itertools.pairwise(times)) * 1000, 2
                ),
            }
        )
    )

    if not mixed:
        return

    def wait_active():
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            current = metrics()
            if current["ifn_serving_active_jobs"] == 2:
                return current
            time.sleep(0.01)
        raise RuntimeError("requests did not overlap")

    if mixed in ("--balanced", "--varied", "--gaps"):
        from http_varied import cases, verify

        def stream_body(body):
            return dict(body, stream=True, stream_options={"include_usage": True})

        def receive(response, expected, started=None, cut=None, first=None):
            channels = {"content": "", "reasoning_content": ""}
            times = []
            finish = usage = None
            for event in events(response):
                if event.get("usage"):
                    usage = event["usage"]
                if not event["choices"]:
                    continue
                choice = event["choices"][0]
                finish = choice.get("finish_reason") or finish
                if text(event):
                    times.append(time.monotonic())
                    for channel in channels:
                        channels[channel] += choice["delta"].get(channel, "")
                    if len(times) == 1:
                        if started:
                            started.set()
                        if first:
                            first()
                    if len(times) == cut:
                        verify(channels, expected[0], partial=True)
                        return None
            check(cut is None, "stream ended before cancellation")
            verify(channels, expected[0])
            check(finish == expected[2] and usage == expected[1], "terminal mismatch")
            gap, index = max(
                (b - a, i) for i, (a, b) in enumerate(itertools.pairwise(times))
            )
            if mixed == "--gaps":
                print(json.dumps({"fragment_times": times}))
            return round(gap * 1000, 2), index, times[0]

        def run_peer(body, expected, ready):
            with request(path, stream_body(body)) as response:
                return receive(response, expected, started=ready)

        def exercise(
            pool, count, name, survivor, incoming, reference, other, delay, cut, stage
        ):
            before = metrics()
            begin = time.monotonic()
            ready = Event()
            peer = None

            def launch():
                nonlocal peer
                peer = pool.submit(run_peer, survivor, reference, ready)
                check(ready.wait(15), "peer failed to start")

            if stage == "prefill":
                launch()
                pending = send(path, stream_body(incoming))
                try:
                    wait_active()
                    check(
                        not select.select([pending.sock], [], [], delay)[0],
                        "replacement already responded",
                    )
                    start = time.monotonic()
                finally:
                    pending.close()
            else:
                with request(path, stream_body(incoming)) as response:
                    receive(response, other, cut=cut, first=launch)
                    start = time.monotonic()
            cancelled = retired(count + 1)
            drain = round((time.monotonic() - start) * 1000, 2)
            outcome = 'ifn_serving_jobs_total{outcome="cancelled"}'
            check(cancelled[outcome] == before[outcome] + 1, "wrong disposition")
            inputs = "ifn_serving_input_tokens_total"
            outputs = "ifn_serving_generated_tokens_total"
            generated = cancelled[outputs] - before[outputs]
            check(
                cancelled[inputs] - before[inputs] == other[1]["prompt_tokens"],
                "cancelled before native admission",
            )
            check(
                generated == 0
                if stage == "prefill"
                else 0 < generated < incoming["max_tokens"],
                "wrong cancellation phase",
            )
            check(not peer.done(), "peer ended before replay")
            check(regular(incoming) == other, "reused slot replay mismatch")
            gap, index, _ = peer.result()
            elapsed = time.monotonic() - begin
            event_ms = cancellation_ms(before, cancelled, drain)
            count += 3
            drained(count)
            after = metrics()
            offsets = [
                after[k] - before[k]
                for k in (
                    'ifn_serving_refill_admissions_total{slot="0"}',
                    'ifn_serving_refill_admissions_total{slot="1"}',
                )
            ]
            check(
                offsets == ([0, 2] if stage == "prefill" else [1, 1]),
                ("unexpected slots", offsets),
            )
            print(
                json.dumps(
                    {
                        "case": name,
                        "stage": stage,
                        "retired": count,
                        "cancel_ms": drain,
                        "generated_before_cancel": generated,
                        "peer_gap_ms": gap,
                        "gap_index": index,
                        "event_ms": round(event_ms, 3),
                        "useful_tps": (
                            reference[1]["completion_tokens"]
                            + other[1]["completion_tokens"]
                        )
                        / elapsed,
                        "elapsed_s": elapsed,
                        "slot_refills": offsets,
                    }
                )
            )
            return count

        if mixed in ("--balanced", "--gaps"):
            panel = cases(chat)
            if mixed == "--gaps":
                from http_gaps import matched_cases

                panel = matched_cases(chat, send)
            # Reverse which lane finishes first, keeping the prompt pair identical.
            count = 6
            with ThreadPoolExecutor(2) as pool:
                for name, survivor, incoming, _, _ in panel:
                    reference, other = regular(survivor), regular(incoming)
                    count += 2
                    drained(count)
                    for slot in (0, 1, 1, 0):
                        before = metrics()
                        ready = Event()
                        begin = time.monotonic()

                        def submit(
                            lane,
                            survivor=survivor,
                            ready=ready,
                            reference=reference,
                            slot=slot,
                        ):
                            if lane == slot:
                                return pool.submit(regular, short)
                            return pool.submit(run_peer, survivor, reference, ready)

                        tasks = [submit(0)]
                        while metrics()["ifn_serving_jobs_admitted_total"] == count:
                            check(time.monotonic() - begin < 2, "first arrival")
                        tasks.append(submit(1))
                        check(
                            tasks[slot].result() == replay and ready.wait(10),
                            "initial pair",
                        )
                        # Response completion can precede release of the principal permit.
                        retired(count + 1)
                        check(regular(incoming) == other, "refill mismatch")
                        gap, index, first_text = tasks[1 - slot].result()
                        elapsed = time.monotonic() - begin
                        count += 3
                        after = drained(count)
                        changes = [after[k] - before[k] for k in COUNTERS[3:]]
                        check(
                            changes == ([1, 0] if slot == 0 else [0, 1]),
                            ("wrong vacancy", changes),
                        )
                        tokens = sum(
                            r[1]["completion_tokens"]
                            for r in (replay, reference, other)
                        )
                        print(
                            json.dumps(
                                {
                                    "case": name,
                                    "slot": slot,
                                    "begin_s": begin,
                                    "incoming_tokens": other[1]["prompt_tokens"],
                                    "peer_first_ms": round(
                                        1000 * (first_text - begin), 2
                                    ),
                                    "peer_gap_ms": gap,
                                    "gap_index": index,
                                    "elapsed_s": elapsed,
                                    "tokens": tokens,
                                }
                            )
                        )
                        if sample:
                            sample()
            return after

        # Keep the original over-context JSON fixture as a rejection control.
        oversized = next(
            case[2] for case in cases(chat, json_rows=760) if case[0] == "json"
        )
        before = metrics()
        with request(path, oversized, expected=400) as response:
            response.read()
        count = 7
        drained(count)
        limit = "ifn_http_context_limits_total"
        check(metrics()[limit] == before[limit] + 1, "expected context-limit rejection")
        with ThreadPoolExecutor(1) as pool:
            for name, survivor, incoming, delay, cut in cases(chat):
                reference = regular(survivor)
                other = regular(incoming)
                count += 2
                drained(count)
                check(
                    reference[1]["completion_tokens"] == survivor["max_tokens"]
                    and other[1]["completion_tokens"] == incoming["max_tokens"],
                    (name, "short isolated generation"),
                )
                print(
                    json.dumps(
                        {"case": name, "survivor": reference[1], "incoming": other[1]}
                    )
                )

                for stage in ("prefill", "decode"):
                    count = exercise(
                        pool,
                        count,
                        name,
                        survivor,
                        incoming,
                        reference,
                        other,
                        delay,
                        cut,
                        stage,
                    )
        check(regular(short) == replay, "post-pressure replay mismatch")
        final = drained(count + 1)
        print(json.dumps({"retired": count + 1, "ready": True, "retained": 0}))
        return final

    # Compare both content channels and usage under pressure to isolated decode.
    isolated = regular({k: v for k, v in stream.items() if not k.startswith("stream")})
    check(isolated[1]["completion_tokens"] == 256, "stream too short for reuse")
    retired(7)

    def consume(barrier=None, slow=False, started=None):
        if barrier:
            barrier.wait(timeout=10)
        channels = {"content": "", "reasoning_content": ""}
        finish = usage = None
        with request(path, stream) as response:
            for event in events(response):
                if event.get("usage"):
                    usage = event["usage"]
                if not event["choices"]:
                    continue
                choice = event["choices"][0]
                finish = choice.get("finish_reason") or finish
                if text(event):
                    for name in channels:
                        channels[name] += choice["delta"].get(name, "")
                    if started:
                        started.set()
                    if slow:
                        time.sleep(0.08)
        check(finish == "length" and usage == isolated[1], "stream terminal mismatch")
        check(
            all(value == isolated[0][name] for name, value in channels.items()),
            "stream content mismatch",
        )

    def refills(values):
        return sum(
            values[f'ifn_serving_refill_admissions_total{{slot="{i}"}}']
            for i in range(2)
        )

    with ThreadPoolExecutor(2) as pool:
        gate = Barrier(2)
        slow = pool.submit(consume, gate, True)
        fast = pool.submit(consume, gate)
        before = wait_active()
        for _ in range(4):
            with request(path, short, expected=429) as response:
                check(response.getheader("Retry-After") == "1", "missing retry hint")
                response.read()
        fast.result()
        check(not slow.done(), "slow reader did not overlap fast completion")
        slow.result()
        after = retired(9)
        check(
            refills(after) == refills(before) == refills(values),
            "simultaneous arrivals did not start as a pair",
        )
        print(json.dumps({"simultaneous": 2, "rejected": 4, "slow_reader_ms": 80}))

        # Synchronize with live work instead of guessing when a prompt starts.
        count = 9
        waves = 3
        samples = []
        if mixed == "--sustained":
            import http_resources

            waves = http_resources.WAVES
        for wave in range(waves):
            started = Event()
            survivor = pool.submit(consume, None, False, started)
            check(started.wait(15), "survivor did not start")
            admitted = metrics()
            pending = send(path, long)
            try:
                wait_active()
                check(
                    not select.select([pending.sock], [], [], 0.15)[0],
                    "replacement already responded",
                )
                start = time.monotonic()
            finally:
                pending.close()
            count += 1
            cancelled = retired(count)
            drain = time.monotonic() - start
            check(
                cancelled['ifn_serving_jobs_total{outcome="cancelled"}'] == wave + 2,
                "missing replacement cancellation",
            )
            for _ in range(6):
                check(regular(short) == replay, "reused slot replay mismatch")
                count += 1
                retired(count)
            survivor.result()
            count += 1
            current = retired(count)
            check(refills(current) - refills(after) == 7, "lost live admissions")
            after = current
            if mixed == "--sustained":
                drained(count)
                samples.append(http_resources.snapshot(pid))
                print(json.dumps({"wave": wave, "idle": samples[-1]}))
            print(
                json.dumps(
                    {
                        "wave": wave,
                        "retired": count,
                        "cancellation_s": round(drain, 3),
                        "event_ms": cancellation_ms(admitted, cancelled, drain * 1000),
                        "refills": refills(current),
                    }
                )
            )
    check(regular(short) == replay, "post-pressure replay mismatch")
    final = drained(count + 1)
    if samples:
        print(json.dumps({"idle_growth": http_resources.growth(samples)}))
    print(json.dumps({"retired": count + 1, "ready": True, "retained": 0}))

    return final


def endurance(port, key, pid, backend=None, offsets=None, monitor=None):
    import http_resources

    if offsets is None:
        offsets = dict.fromkeys(COUNTERS, 0)
    references = {}
    samples = {"--mixed": [], "--varied": []}
    start = time.monotonic()
    for cycle, mode in enumerate(itertools.cycle(samples), 1):
        final = qualify(port, key, mode, pid, offsets, references, backend)
        for name in COUNTERS:
            offsets[name] += int(final[name])
        idle = http_resources.snapshot(pid)
        samples[mode].append(idle)
        if monitor:
            print(json.dumps({"monitor_cycle": cycle, "stats": monitor()}))
        elapsed = time.monotonic() - start
        print(
            json.dumps(
                {
                    "cycle": cycle,
                    "mode": mode,
                    "elapsed_s": round(elapsed, 3),
                    "counters": offsets,
                    "idle": idle,
                    "references": len(references),
                }
            )
        )
        if elapsed >= 8 * 3600:
            break
    for mode, series in samples.items():
        print(
            json.dumps(
                {
                    "mode": mode,
                    "samples": len(series),
                    "idle_growth": http_resources.growth(series, endurance=True),
                }
            )
        )


def fairness(port, key, pid):
    import http_resources

    offsets = dict.fromkeys(COUNTERS, 0)
    references = {}
    samples = []

    def sample():
        idle = http_resources.snapshot(pid)
        samples.append(idle)
        print(json.dumps({"idle": idle}))

    for cycle in range(3):
        for mode in ("--balanced", "--varied"):
            final = qualify(port, key, mode, pid, offsets, references, sample=sample)
            for name in COUNTERS:
                offsets[name] += int(final[name])
            print(json.dumps({"cycle": cycle, "mode": mode, "counters": offsets}))
        sample()
    check(len(samples) == 51, "missing drained snapshots")
    digest = hashlib.sha256(json.dumps(references, sort_keys=True).encode()).hexdigest()
    print(
        json.dumps(
            {
                "reference_sha256": digest,
                "idle_growth": http_resources.growth(samples, endurance=True),
            }
        )
    )


def main(server, provider, model, manifest, mode=None):
    check(
        mode
        in (
            None,
            "--mixed",
            "--sustained",
            "--balanced",
            "--varied",
            "--endurance",
            "--fairness",
            "--gaps",
        ),
        "expected --balanced, --mixed, --sustained, --varied, --fairness, --gaps or --endurance",
    )
    pins = re.findall(r'"([0-9a-f]{64})"', Path(manifest).read_text())
    check(len(pins) == 28, "expected the pinned Small manifest")
    key = secrets.token_hex(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("INKLEBERRY_")}
    env.update(
        INKLEBERRY_API_KEY=key,
        INKLEBERRY_TOKENIZER_SHA256=pins[2],
        INKLEBERRY_WEIGHTS_SHA256=hashlib.sha256("".join(pins).encode()).hexdigest(),
        INKLEBERRY_SERVE_POLICY="throughput",
        INKLEBERRY_SERVE_REFILL="1",
        INKLEBERRY_SERVE_PREFILL_SLICES="0",
    )
    if mode:
        env["INKLEBERRY_SERVE_COHORT_WAIT_MS"] = "100"
    command = [server, model, provider, "0", "small"]
    for name in ("API_KEY", "SERVE_POLICY", "SERVE_REFILL", "SERVE_PREFILL_SLICES"):
        invalid = env.copy()
        del invalid["INKLEBERRY_" + name]
        check(
            subprocess.run(command, check=False, env=invalid, timeout=10).returncode
            == 2,
            name,
        )
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, env=env, text=True)
    try:
        check(select.select([proc.stdout], [], [], 360)[0], "startup deadline")
        line = proc.stdout.readline()
        check(line, "startup failed")
        port = json.loads(line)["port"]
        if mode == "--endurance":
            endurance(port, key, proc.pid)
        elif mode == "--fairness":
            fairness(port, key, proc.pid)
        else:
            qualify(port, key, mode, proc.pid)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    check(proc.returncode == 0, "unclean server shutdown")


if __name__ == "__main__":
    main(*sys.argv[1:])
