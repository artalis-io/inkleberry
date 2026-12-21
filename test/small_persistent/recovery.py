# SPDX-License-Identifier: Apache-2.0
"""Isolated two-generation drill. Service supervision remains external."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time


class Fence:
    """One current generation. A failed drain permanently disables replacement."""

    def __init__(self):
        self.generation = 0
        self.state = "idle"

    def start(self):
        if self.state != "idle" or self.generation >= 2:
            raise RuntimeError("replacement denied")
        self.generation += 1
        self.state = "starting"
        return self.generation

    def event(self, generation, label):
        if generation != self.generation:
            return False
        edges = {("starting", "prepared"): "probing", ("probing", "ready"): "ready",
                 ("ready", "partial"): "streaming", ("ready", "complete"): "complete"}
        target = edges.get((self.state, label))
        if not target:
            return False
        self.state = target
        return True

    def withdraw(self):
        if self.state in ("idle", "quarantined"):
            raise RuntimeError("no live worker to withdraw")
        self.state = "draining"

    def retire(self, reaped, reclaimed):
        if self.state != "draining" or not reaped or not reclaimed:
            self.state = "quarantined"
            raise RuntimeError("pair quarantined")
        self.state = "idle"


def guard():
    for key in ("GPU0", "GPU1"):
        env = dict(os.environ, INKLEBERRY_TEST_GPU_UUID=os.environ[key])
        subprocess.run([sys.executable, "tools/run_cuda_smoke.py",
                        os.environ["CUDA_ROOT"] + "/lib64", "/bin/true"],
                       env=env, timeout=15, check=True)


def exercise(fence, command, stall):
    guard()
    generation = fence.start()
    start = time.monotonic()
    child = subprocess.Popen(command + ["stall" if stall else "replace"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    pending = b""
    try:
        # Each worker gets its own pipe. Bind its generation in the parent.
        for label, budget in (("prepared", 300), ("ready", 90),
                              ("partial" if stall else "complete", 60)):
            deadline = time.monotonic() + budget
            while b"\n" not in pending:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([child.stdout], [], [], left)[0]:
                    raise TimeoutError(label)
                chunk = os.read(child.stdout.fileno(), 256)
                if not chunk or len(pending) + len(chunk) > 256:
                    raise RuntimeError("invalid or truncated control output")
                pending += chunk
            line, pending = pending.split(b"\n", 1)
            if line != label.encode() or not fence.event(generation, label):
                raise RuntimeError("out of order or stale event")
            print(generation, label, round(time.monotonic()-start, 3), flush=True)
        if stall:
            if pending or select.select([child.stdout], [], [], 1.0)[0]:
                raise RuntimeError("expected a stalled callback")
        elif child.wait(timeout=10) or pending or child.stdout.read(1):
            raise RuntimeError("replacement teardown failed")
    finally:
        fence.withdraw()
        stop = time.monotonic()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    fence.retire(False, False)
        child.stdout.close()
        if fence.event(generation, "complete"):
            raise RuntimeError("late publication")
        try:
            guard()
        except (subprocess.SubprocessError, OSError):
            fence.retire(True, False)
        fence.retire(True, True)
        print(generation, "reclaimed", child.returncode, round(time.monotonic()-stop, 3), flush=True)
    if stall and child.returncode not in (-15, -9):
        raise RuntimeError("worker did not exit under supervision")


def checks():
    for reaped, reclaimed in ((False, False), (False, True), (True, False)):
        f = Fence()
        f.start()
        f.withdraw()
        try:
            f.retire(reaped, reclaimed)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("uncertain retirement")
        denied(f)
        try:
            f.withdraw()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("lost quarantine")
    f = Fence()
    old = f.start()
    if f.event(old, "ready") or f.event(old, "complete"):
        raise RuntimeError("early publication")
    denied(f)
    f.withdraw()
    denied(f)
    f.retire(True, True)
    new = f.start()
    for label in ("prepared", "ready", "complete"):
        if f.event(old, label) or not f.event(new, label):
            raise RuntimeError("generation confusion")
    f.withdraw()
    f.retire(True, True)
    denied(f)
    print("generation, quarantine and retry budget checks passed", flush=True)


def denied(fence):
    try:
        fence.start()
    except RuntimeError:
        return
    raise RuntimeError("unexpected restart")


if __name__ == "__main__":
    checks()
    if sys.argv[1:] == ["--check"]:
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit("expected child path and fresh fixture path")
    import fcntl
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    devices = [os.environ[k] for k in ("GPU0", "GPU1")]
    if devices[0] == devices[1] or not all(d.startswith("GPU-") for d in devices):
        sys.exit("expected two distinct GPU UUIDs")
    os.environ.update(CUDA_VISIBLE_DEVICES=",".join(devices), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      OMP_NUM_THREADS="6")
    with Path(sys.argv[2]).open("x") as out:
        for key, index in (("HELD", 0), ("CODE", 1)):
            data = json.loads(Path(os.environ[key]).read_bytes())
            ids, predictions = data["prompts"][index], data["runs"][index]["tokens"]
            if (data["revision"] != "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
                    or data["prefill_profile"] != "native-nvfp4x4-f32-v1"
                    or data["continuation"] != "scalar-stripe-v1"
                    or len(ids) != 8192 or len(predictions) != 512):
                sys.exit("incorrect fixture")
            print(*ids, *predictions[:4], file=out)
    with open(os.environ["GPU_LOCK"], "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fence = Fence()
        cmd = [sys.argv[1], os.environ["MODEL"], sys.argv[2]]
        exercise(fence, cmd, True)
        time.sleep(1)
        exercise(fence, cmd, False)
