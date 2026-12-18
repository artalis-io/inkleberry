# Experimental Small worker recovery

P3 builds on the signed P2 provider at `a8cd64a9f488fb16c57bb4d30fc9bb00f908be3c`.
The [provider design](../../design/inkling2-small-provider.md) assigns process replacement
to an external supervisor. The Python supervisor here is a qualification harness.
The installed inference path and its consumer run in native C.

## What survives a failure

A fatal drain takes precedence over cancellation. The current request ends in error,
a previously sealed success stays readable, and a prepared sibling gets a terminal
GPU error on dispatch with zero tokens and no worker access. New requests are refused.
An error during pre-close synchronization leaves ownership intact for a retry.
Once destructive teardown starts, an error permanently blocks another teardown of
that owner. The process must exit. Even successful cleanup of a poisoned session
does not authorize a new worker in that process.

The harness gives each child a private pipe, withdraws publication rights before
termination and requires both process exit and successful idle checks on the reserved
GPU pair. Missing evidence quarantines the pair. One replacement is allowed after
a one-second delay. A caller that received partial output must handle the interrupted
request explicitly. The harness never retries it.

## Isolated core-1 run

Two RTX PRO 6000 Blackwell Max-Q devices, CUDA 13.5, original Small checkpoint
`885d78bfca61a7e9a498e33cfa7ad35850533b8c`. Both installed-provider
processes checked the exact first four greedy IDs for each of two 8,192-token
inputs (held-out template 0 and repository code 1) before signaling readiness.
Times are seconds since each process launch except for the final column.

| Worker | Prepared | Ready | Last event | Withdrawal to verified idle |
|---|---:|---:|---|---:|
| Initial | 99.143 | 123.611 | 132.473, first token followed by deliberate stall | 5.846 |
| Replacement | 98.262 | 121.596 | 139.366, new code request and clean close | 0.228 |

After a one-second stall observation the first child exited on SIGTERM.
Both idle checks reported 2 and 26 MiB. The replacement's 121.596 seconds
excludes prior cleanup, backoff and admission checks. This single drill gives
no recovery-time guarantee. We did not induce a physical GPU failure, reset
a device, install a watchdog or change a serving unit.

The Linux GCC and Clang ASan/UBSan schedules use a worker double to check
publication on either side of a fatal drain, suppression of late cancellation,
close failure and process-level admission. The host-only supervisor checks cover
out-of-order and stale events, failed reclamation and exhausted retries.
The final supervisor additionally refuses withdrawal from an already quarantined
or idle state. That guard was checked locally after the live run started.

## Reproduction

Use an exclusive reservation and the environment exports from the
[persistent worker run](persistent-worker.md). Use a fresh fixture path and
the same cooperative lock as other users of the GPU pair. The fault binary
runs directly against the private executor. Only the replacement drill exercises
the installed shared provider.

```bash
set -euo pipefail
bash test/small_persistent/protocol.sh
CC=clang bash test/small_persistent/protocol.sh
python3 test/small_persistent/recovery.py --check
bash test/small_persistent/build.sh qualified faults
bash test/small_persistent/provider.sh qualified install && gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinstall/include test/small_persistent/recovery.c -Linstall/lib -Wl,-rpath,$PWD/install/lib -linkleberry-small -o recovery
python3 test/small_persistent/recovery.py ./recovery fixture 2>&1 | tee drill.log
grep -q '^2 reclaimed 0 ' drill.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" OMP_NUM_THREADS=6
exec 9>>"$GPU_LOCK"
flock -w 240 9
trap 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv' EXIT
for g in "$GPU0" "$GPU1"; do
    INKLEBERRY_TEST_GPU_UUID=$g python3 -B tools/run_cuda_smoke.py "$CUDA_ROOT/lib64" /bin/true
done
ulimit -c 0
timeout 10m ./qualified/faults "$MODEL" 2>&1 | tee faults.log
```

The run reused the checksum-verified P2 CUDA build. The provider SHA-256 was
`f47e09e82aed50d3918d68cf0de89928d14cdda0dca69572bfebfa7f07d2a846`.
The isolated lab was `$campaign/p3-1797633285396`.

## Injection results

All 14 injected statuses occurred exactly once. Each trial used a new executor,
required invalid output and a terminal GPU error, rejected subsequent generation
and retirement, then required successful cleanup.

| Host call boundary | Before and after | Passed |
|---|---|---:|
| Prompt upload submission | Each GPU | 4/4 |
| Stripe completion | Layers 23 and 47 | 4/4 |
| Output projection | GPU 0 | 2/2 |
| Sequence reset | Each GPU | 4/4 |

A separate lost-acknowledgement trial performed real teardown, reported failure
and confirmed a second close never invoked the consumed owner. These injections
test host handling of errors around real calls. They do not model arbitrary
in-flight DMA corruption or a permanently unresponsive driver.

Local evidence bundle `inkleberry-small-p3-20261218` includes the live harness,
`drill.log`, `faults.log`, host logs, build and source fingerprints and a verified
SHA-256 manifest. The initial local namespace check rejected the fault macros.
The rerun passed with exact test-only bindings, along with admission, installation
and lint checks. No hosted CI or production rollout was performed.
