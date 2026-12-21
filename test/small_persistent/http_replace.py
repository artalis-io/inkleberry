# SPDX-License-Identifier: Apache-2.0
"""Bounded isolated model switch drill. Only test workers and a private HS_ROOT."""

import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from http_gateway import (
    ALIAS,
    CHAT,
    counters,
    definition,
    gateway,
    overlap,
    prompt,
    read,
    record,
    request,
    worker,
)
from http_refill import check
from recovery import guard

MINI = "inkling-mini"


def reclaimed():
    for _ in range(10):
        try:
            guard()
            return
        except subprocess.CalledProcessError:
            time.sleep(1)
    raise RuntimeError("replacement denied: GPU reclamation unverified")


def probe(port, key, alias):
    data = json.loads(read(port, CHAT, 200, prompt(alias), key))
    check(data["usage"]["completion_tokens"] > 0, "empty probe")
    return data["choices"][0]["message"]


def partial(port):
    body = dict(prompt(), stream=True)
    with request(port, CHAT, body) as a, request(port, CHAT, body) as b:
        check(a.status == b.status == 200, "streams failed before injection")
        check(counters(port)["ifn_serving_active_jobs"] == 2, "no live pair")
        for r in (a, b):
            events = []
            try:
                for line in r:
                    if line.startswith(b"data:"):
                        events.append(line)
            except (http.client.IncompleteRead, ConnectionResetError):
                pass
            check(any(b'"delta"' in line for line in events), "no partial output")
            check(not any(b"[DONE]" in line for line in events), "false success")


def exercise(root, server, provider, model, manifest, fault, mini_provider, mini_model):
    check(Path(fault).name == "terminal-test-only.so", "wrong failure fixture")
    mini = (server, mini_provider, mini_model, manifest, "ar")
    source = root / "etc/herding-sparks/infer" / (MINI + ".json")
    # Keep one gateway alive across generations. Publish no candidate until
    # a real inference probe and native concurrency evidence are available.
    reclaimed()
    with worker(*mini) as (first, port):
        body = dict(prompt(MINI), stream=True)
        with request(port, CHAT, body) as r:
            live = counters(port)
            check(
                live["ifn_serving_active_jobs"] == 1 and b"data: [DONE]" in r.read(),
                "Mini probe",
            )
        record(root, definition(port, MINI, server, mini_provider), live)
        with gateway(root, [MINI, ALIAS]) as (gp, key, cli, _snapshot):
            baseline = probe(gp, key, MINI)

            def drain():
                cli("drain", "--all", "--wait", "10", "--port", str(gp))
                read(gp, CHAT, 503, prompt(MINI), key)

            drain()
            first.terminate()
            check(first.wait(timeout=90) == 0, "old process shutdown")
            reclaimed()
            with worker(server, fault, model, manifest) as (bad, bp):
                partial(bp)
                check(bad.wait(timeout=60) == 1, "poisoned process did not fail closed")
                check(bad.pid != first.pid, "stale worker")
            reclaimed()
            print(json.dumps({"failed": bad.pid, "reaped": True}))
            with worker(*mini) as (rollback, rp):
                check(probe(rp, None, MINI) == baseline, "rollback probe")
                record(root, definition(rp, MINI, server, mini_provider), live)
                cli("undrain", "--all")
                check(probe(gp, key, MINI) == baseline, "rollback through HS")
                print(json.dumps({"rollback": rollback.pid}))
                drain()
            check(rollback.returncode == 0, "rollback cleanup")
            reclaimed()
            with worker(server, provider, model, manifest) as (new, np):
                observed = overlap(np, ALIAS)
                target = probe(np, None, ALIAS)
                source.unlink()
                record(root, definition(np, ALIAS, server, provider), observed)
                cli("undrain", "--all")
                check(probe(gp, key, ALIAS) == target, "replacement probe")
                ids = [
                    d["id"]
                    for d in json.loads(read(gp, "/v1/models", 200, key=key))["data"]
                ]
                check(ids == [ALIAS], ids)
                print(json.dumps({"replacement": new.pid, "discovered": ids}))
                cli("drain", "--all", "--wait", "10", "--port", str(gp))
            check(new.returncode == 0, "replacement cleanup")
    reclaimed()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HS_ROOT"] = tmp
        os.environ.pop("DATA_ROOT", None)
        exercise(Path(tmp), *sys.argv[1:])
