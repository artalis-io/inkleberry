# SPDX-License-Identifier: Apache-2.0
"""Linux idle snapshots for the dual-GPU Small HTTP qualification."""

import subprocess
import time
from pathlib import Path
from statistics import median

WAVES = 32
WARMUP = 2


def snapshot(pid):
    root = Path("/proc") / str(pid)
    status = {
        line.split(":")[0]: line.split(":")[1].strip()
        for line in (root / "status").read_text().splitlines()
        if ":" in line
    }
    sample = {
        "time_ns": time.monotonic_ns(),
        "pid": pid,
        "threads": int(status["Threads"]),
        "fds": len(list((root / "fd").iterdir())),
    }
    for field in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmPin", "VmLck", "VmSwap"):
        value, unit = status[field].split()
        if unit != "kB":
            raise ValueError(f"Unknown unit for {field}")
        sample[field] = int(value) / 1024
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    devices = {}
    for line in rows.splitlines():
        device, process, memory = (field.strip() for field in line.split(","))
        if int(process) == pid:
            if device in devices or int(memory) <= 0:
                raise ValueError("Invalid GPU memory sample")
            devices[device] = int(memory)
    if len(devices) != 2:
        raise ValueError("Expected the serving process on both GPUs")
    return {**sample, **devices}


def growth(samples, *, endurance=False):
    incomplete = len(samples) < WAVES if endurance else len(samples) != WAVES
    if incomplete or any(
        set(s) != set(samples[0]) or s["pid"] != samples[0]["pid"] for s in samples
    ):
        raise ValueError("Incomplete run or changed worker/device identity")
    # Compare drained states only. File-backed checkpoint pages may be reclaimed.
    steady = samples[WARMUP:]
    limits = {
        "RssAnon": 32,
        "VmPin": 0,
        "VmLck": 0,
        "VmSwap": 0,
        "fds": 0,
        "threads": 0,
    }
    limits.update({k: 0 for k in steady[0] if k.startswith("GPU-")})
    if len(limits) != 8:
        raise ValueError("Expected two GPU counters")
    changes = {}
    for key, limit in limits.items():
        first = median(s[key] for s in steady[:5])
        last = median(s[key] for s in steady[-5:])
        changes[key] = last - first
        if changes[key] > limit:
            raise ValueError(f"{key} grew by {changes[key]} (limit {limit})")
    return changes
