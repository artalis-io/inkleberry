#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the experimental Small provider through the real loopback HTTP scheduler."""

import hashlib
import http.client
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


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def qualify(port, key):
    def request(path, data=None, auth=True):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if auth:
            headers["Authorization"] = "Bearer " + key
        client.request(
            "POST" if data else "GET", path, json.dumps(data) if data else None, headers
        )
        response = client.getresponse()
        check(response.status == (200 if auth else 401), (path, response.status))
        if data and auth:
            check(
                response.getheader("X-Inkleberry-Execution-Profile")
                == "small-bf16-nvfp4x4-review-v1",
                "unexpected arithmetic profile",
            )
        return response

    def metrics():
        with request("/metrics") as response:
            return dict(
                (k, float(v))
                for k, v in (
                    line.split()
                    for line in response.read().decode().splitlines()
                    if line.startswith("ifn_serving_") and len(line.split()) == 2
                )
            )

    def retired(count):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            values = metrics()
            if values["ifn_serving_jobs_retired_total"] == count:
                return values
            time.sleep(0.1)
        raise RuntimeError(f"expected {count} retirements")

    path = "/v1/chat/completions"

    def chat(text, limit):
        return dict(
            model="inkling-small",
            messages=[dict(role="user", content=text)],
            max_tokens=limit,
            temperature=0,
        )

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
        return msg, answer["usage"]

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
            dict(
                retired=6,
                refill=1,
                disconnected=1,
                stream=usage,
                replacement=replacement[1],
                max_text_gap_ms=round(
                    max(b - a for a, b in zip(times, times[1:])) * 1000, 2
                ),
            )
        )
    )


def main(server, provider, model, manifest):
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
    command = [server, model, provider, "0", "small"]
    for name in ("API_KEY", "SERVE_POLICY", "SERVE_REFILL", "SERVE_PREFILL_SLICES"):
        invalid = env.copy()
        del invalid["INKLEBERRY_" + name]
        check(subprocess.run(command, env=invalid, timeout=10).returncode == 2, name)
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, env=env, text=True)
    try:
        check(select.select([proc.stdout], [], [], 360)[0], "startup deadline")
        line = proc.stdout.readline()
        check(line, "startup failed")
        qualify(json.loads(line)["port"], key)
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
