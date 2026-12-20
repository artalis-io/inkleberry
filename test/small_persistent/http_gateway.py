# SPDX-License-Identifier: Apache-2.0
"""Isolated HS qualification. Never read or edit live service definitions."""

import contextlib
import hashlib
import http.client
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import select
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from http_refill import COUNTERS, check, endurance, qualify

HS = Path("/opt/herding-sparks/bin/hs-gateway")
ALIAS = "inkling-small"
CHAT = "/v1/chat/completions"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request(port, path, body=None, key=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if key:
        headers["Authorization"] = "Bearer " + key
    client.request(
        "GET" if body is None else "POST",
        path,
        None if body is None else json.dumps(body),
        headers,
    )
    return client.getresponse()


def read(port, path, status, body=None, key=None):
    with request(port, path, body, key) as response:
        raw = response.read()
        check(response.status == status, (path, response.status, status))
        return raw


def counters(port):
    raw = read(port, "/metrics", 200)
    return {
        k: int(v)
        for line in raw.decode().splitlines()
        if line.startswith("ifn_")
        for k, v in [line.split()]
        if k in COUNTERS or k == "ifn_serving_active_jobs"
    }


def prompt(alias=ALIAS):
    return {
        "model": alias,
        "messages": [
            {"role": "user", "content": "List all integers from 1 to 1000 in order."}
        ],
        "max_tokens": 64,
        "temperature": 0,
    }


def overlap(port, alias):
    body = dict(prompt(alias), stream=True)
    with request(port, CHAT, body) as a, request(port, CHAT, body) as b:
        for response in (a, b):
            check(response.status == 200, "incomplete admission")
            check(
                response.getheader("X-Inkleberry-Execution-Profile")
                == "small-bf16-nvfp4x4-review-v1",
                "profile",
            )
            check(any(line.startswith(b"data:") for line in response), "missing stream")
        live = counters(port)
        check(live["ifn_serving_active_jobs"] == 2, "no concurrent native work")
        for r in (a, b):
            check(b"data: [DONE]" in r.read(), "missing terminal")
    return live


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(path)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise


@contextlib.contextmanager
def worker(server, provider, model, manifest, profile="small"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("INKLEBERRY_")}
    env.update(
        INKLEBERRY_SERVE_MODE="gateway-managed",
        INKLEBERRY_SERVE_BIND_ADDRESS="127.0.0.1",
    )
    if profile == "small":
        pins = re.findall(r'"([0-9a-f]{64})"', Path(manifest).read_text())
        check(len(pins) == 28, "manifest")
        env.update(
            INKLEBERRY_TOKENIZER_SHA256=pins[2],
            INKLEBERRY_WEIGHTS_SHA256=hashlib.sha256(
                "".join(pins).encode()
            ).hexdigest(),
            INKLEBERRY_SERVE_POLICY="throughput",
            INKLEBERRY_SERVE_REFILL="1",
            INKLEBERRY_SERVE_PREFILL_SLICES="0",
            INKLEBERRY_SERVE_COHORT_WAIT_MS="100",
        )
    elif profile == "ar":
        env.update(
            INKLEBERRY_TOKENIZER_SHA256="7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
            INKLEBERRY_WEIGHTS_SHA256="65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
        )
    proc = subprocess.Popen(
        [server, model, provider, "0", profile],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        check(select.select([proc.stdout], [], [], 360)[0], "startup timeout")
        line = proc.stdout.readline()
        check(line, "startup failed")
        port = json.loads(line)["port"]
        read(port, "/health/ready", 200)
        yield proc, port
    finally:
        stop(proc)


def definition(port, alias, server, provider):
    return {
        "schema_version": 1,
        "service": alias,
        "runtime": {
            "backend": "inkleberry",
            "server_sha256": sha(server),
            "runtime_id": sha(provider),
        },
        "server": {"alias": alias, "host": "127.0.0.1", "port": port, "context": 8192},
    }


def record(root, doc, active):
    # Local fixture only. Record the observed native overlap in HS's result schema.
    alias = doc["service"]
    level = active["ifn_serving_active_jobs"]
    rid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + os.urandom(4).hex()
    result = {
        "schema_version": 2,
        "definition": doc,
        "node": {"hostname": socket.gethostname()},
        "source": "ifn-http-overlap",
        "levels": [{"concurrency": level, "overlap_verified": True}],
        "metrics": active,
    }
    print(json.dumps({"run": rid, "result": result}))
    write(root / "data/benchmarks" / rid / "result.json", result)
    write(
        root / "opt/herding-sparks/policy/gateway/capacity" / (alias + ".json"),
        {
            "schema_version": 1,
            "service": alias,
            "admission_capacity": level,
            "evidence": [rid],
        },
    )
    write(root / "etc/herding-sparks/infer" / (alias + ".json"), doc)


@contextlib.contextmanager
def gateway(root, aliases):
    # Only the credential fixture runs in process. Run the installed daemon unchanged.
    check(os.environ.get("HS_ROOT") == str(root) and root.is_absolute(), "fixture root")
    loader = importlib.machinery.SourceFileLoader("ifn_hs", str(HS))
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(loader.name, loader)
    )
    loader.exec_module(module)
    check(
        module.policy_dir().is_relative_to(root)
        and module.store_dir().is_relative_to(root),
        "unsafe fixture",
    )
    check(module.monitor_path().is_relative_to(root), "monitor must be isolated")
    module.monitor_path().parent.mkdir(parents=True, exist_ok=True)
    module.need_root = lambda verb: None

    def cli(*args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            check(module.main(list(args)) in (None, 0), "HS fixture setup")
        return buf.getvalue().strip()

    policy = {
        "schema_version": 1,
        "name": "qualify",
        "services": aliases,
        "max_tokens": 512,
        "max_concurrent_streams": 2,
        "queue": 0,
    }
    write(module.policy_dir() / "qualify.json", policy)
    cli("principal", "create", "qualify", "--policy", "qualify")
    key = cli("key", "create", "qualify")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with open("gateway.log", "xb") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                str(HS),
                "serve",
                "--port",
                str(port),
                "--monitor-interval",
                "1",
                "--retry-after",
                "1",
            ],
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(100):
                check(proc.poll() is None, "HS startup failed")
                try:
                    read(port, "/hs-gateway/health", 200)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("HS startup deadline")

            def snapshot():
                check(proc.poll() is None, "gateway exited")
                monitor = json.loads(module.monitor_path().read_text())
                check(
                    -0.001 <= time.time() - monitor["t"] < 5
                    and monitor["schema_version"] == 1
                    and "full" in monitor["queue"]
                    and "services" in monitor["latency"],
                    "missing or stale HS metrics",
                )
                return monitor

            yield port, key, cli, snapshot
            monitor = snapshot()
            print(json.dumps({"gateway_monitor": monitor}))

        finally:
            stop(proc)
    check(proc.returncode == 0, "HS exit")


def run(root, server, provider, model, manifest, mode):
    with worker(server, provider, model, manifest) as (proc, bp):
        record(root, definition(bp, ALIAS, server, provider), overlap(bp, ALIAS))
        with gateway(root, [ALIAS]) as (gp, key, _cli, snapshot):
            ids = [
                d["id"]
                for d in json.loads(read(gp, "/v1/models", 200, key=key))["data"]
            ]
            check(ids == [ALIAS], ids)
            read(gp, CHAT, 401, prompt(), "invalid")
            read(gp, CHAT, 403, prompt("not-allowed"), key)
            read(gp, CHAT, 400, dict(prompt(), max_tokens=513), key)
            read(gp, "/metrics", 404, key=key)
            base = counters(bp)
            check(base[COUNTERS[0]] == base[COUNTERS[1]] == 2, "unexpected admission")
            print(
                json.dumps(
                    {
                        "discovered": ids,
                        "gateway_sha256": sha(HS),
                        "common_sha256": sha(HS.with_name("hs_common.py")),
                    }
                )
            )
            if mode == "--endurance":
                endurance(gp, key, proc.pid, bp, base, snapshot)
            else:
                check(mode in ("--mixed", "--varied"), "unknown mode")
                qualify(gp, key, mode, proc.pid, base, backend=bp)
    check(proc.returncode == 0, "backend exit")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HS_ROOT"] = tmp
        os.environ.pop("DATA_ROOT", None)
        run(Path(tmp), *sys.argv[1:])
