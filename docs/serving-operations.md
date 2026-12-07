# Mini serving: operator quick guide

Reviewed 7 December 2026 against runtime merge
`bbc84e8b659a8cee31d60fb33ff205cc5737a681`. The corrected [mixed-cohort endurance passed](validation/cohort-endurance-2026-12-07.md)
for its pinned configuration. Exact v0.2.0 archive/load/recovery acceptance is in
the [release qualification record](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json). Start with the
[readiness matrix](release-readiness.md) and [release checklist](mini-release-checklist.md).
Historical singleton results do not qualify the current batching candidate.

## Select the contract before starting

One process loads one model and has one GPU execution owner. Choose a policy for
that worker's lifetime; it cannot switch arithmetic when another user joins.

| Configuration | Contract |
| --- | --- |
| `POLICY=latency`, `PROFILE=ar` | Default singleton AR, legacy numerical profile, no cohort wait. |
| `POLICY=latency`, `PROFILE=fixed` or `adaptive` | Explicit singleton speculation; requires verified compatible MTP assets. |
| `POLICY=throughput`, `PROFILE=ar` | Greedy B=2 `grouped-mma-v1`; solo requests retain padded grouped arithmetic. Prefix reuse must be off. |
| Throughput plus `REFILL=1` | FIFO admission into vacated lanes. Prompt slices default on; `PREFILL_SLICES=0` explicitly selects synchronous admission. |

Names in this table use the `INKLEBERRY_SERVE_` prefix. Omit `REFILL` when off;
the current numeric parser rejects explicit `REFILL=0`. Do not infer the same
rule for `TOOLS`, `PREFIX_CACHE` or `PREFILL_SLICES`, which accept explicit zero.
Use the [service example](../deploy/service.env.example) from the selected release.
HTTP B=4/B=8, batched speculation, concurrent GPU prefill and mixed numerical
profiles within one worker are not supported. See [policy details](fixed-cohort-serving.md).

## Limits are configuration, not measured capacity

Defaults below are from the native composition root. Parser maxima are syntax
bounds, not memory/performance promises. Provision against measured peak host/GPU
usage for the exact policy, context and workload, with headroom.

| Setting (`INKLEBERRY_SERVE_…`) | Default | Accepted values / meaning |
| --- | ---: | --- |
| `CONNECTIONS` | 64 | 1..1024 connections; not that many executing generations. |
| `RETAINED` | 16 | 1..1024 jobs, including queued, executing and cleanup/drain ownership. |
| `QUEUED` | 8 | 1..1024 and <= retained; bounded FIFO waiting capacity. |
| `PER_PRINCIPAL` | 2 | 1..1024 and <= retained; a shared key shares this quota. |
| `CONTEXT_TOKENS` | 8192 | 64..1,048,576 reservation; larger accepted values do not establish usable context. |
| `QUEUE_MS` | 30000 | 1..600000, <= total deadline; waiting does not refresh the request budget. |
| `DEADLINE_MS` | 120000 | 1..3600000, total request budget including queue/prefill. Cancellation is cooperative. |
| `STALL_MS` | 5000 | 1..600000; pending output without progress, not prefill without output. |
| `SHUTDOWN_MS` | 30000 | 1..60000; native graceful-drain budget, separate from supervisor escalation. |
| `COHORT_WAIT_MS` | 2 | 1..100; throughput only, also subject to event-loop tick granularity. |

The CLI also sets fixed bounds: 1 MiB request body, 1 MiB assembled answer,
256 KiB transport output per response, and 64 x 4096-byte output-ring slots per
retained job. Input envelope limits are 2 MiB (text) / 4 MiB (tool mode).
These are separate budgets; none is a total RSS/VRAM cap. Context/KV reservations,
weights, private histories, activations and CUDA workspaces add memory. Optional
`HOST_BUDGET_MIB` bounds provider-owned host allocations for prefix reuse; it is
not a process or GPU memory limit. Throughput currently forbids prefix reuse.

A full native output ring cancels that member instead of blocking its peer.
Slow network readers have bounded buffering and stall handling. For throughput,
`active_jobs` counts members, not shared-owner dispatch authority: a retained
owner can still block admission when live-job count reaches zero.

Prompt slices are <=2048 tokens per operation, not a millisecond latency bound.
The [transport rounding fix](deadline-timer-ordering.md) prevents the identified
equal-budget timer race; it does not forcibly interrupt a kernel/driver call.

## Install, preflight and start

Supply the driver/toolkit, one approved GPU UUID, immutable model files, verified
artifact hashes and private credentials externally. Do not stop another GPU
service to follow this guide without its owner's approval. Keep the listener on
loopback; external TLS/access policy is separately managed. The built-in key is
one trust domain, not user/tenant administration.

For development, use the [README build/run commands](../README.md#run-the-http-server).
For supervised Linux operation, use the [package installation procedure](serving-package.md).
Select a unique instance, free port and verified extracted release. Keep its
external `.env` in systemd EnvironmentFile syntax; never source/eval it as shell.
The key file is mode 0600; do not put it in `INKLEBERRY_API_KEY` in service mode.

After installing the matching unit template and external instance files, these
checks do not start an inference worker:

```sh
instance=demo
RELEASE=/absolute/verified/instance/releases/archive-root
systemctl --user show-environment >/dev/null
systemd-run --user --quiet --wait --pipe --collect \
  --unit "inkleberry-review-$instance-$$" \
  --property="EnvironmentFile=$HOME/.config/inkleberry/$instance.env" \
  --property="LoadCredential=api-key:$HOME/.config/inkleberry/$instance.key" \
  "$RELEASE/bin/inkleberry-serve" --check-config
```

A config pass checks syntax, relationships, readable paths and private credentials.
It does not load CUDA, verify full model hashes or prove optional provider support;
real startup must pass those checks before readiness. Activate only after approval,
using the trusted SHA256SUMS digest from the verified release record:

```sh
"$RELEASE/share/inkleberry/activate.sh" "$instance" "$RELEASE" "$EXPECTED_SUMS"
systemctl --user enable "inkleberry@$instance.service"
systemctl --user status "inkleberry@$instance.service" --no-pager
curl --fail --max-time 5 http://127.0.0.1:8080/health/ready
```

Use the configured port if it differs from 8080. Activation stops the previous
worker and has a cold-start outage. Boot activation needs a functioning user
manager and administrator-managed lingering. This guide makes no host changes.

## Observe and act

Health endpoints are unauthenticated. Models, chat and metrics follow the
configured authorization policy. Configure your collector with its private
credential as described in [metrics](serving-qualification.md). Retain payload-free
JSONL logs; never add prompts, completions or keys to incident reports.

```sh
systemctl --user show "inkleberry@$instance.service" \
  -p ActiveState -p SubState -p NRestarts -p ExecMainStatus -p MemoryCurrent
journalctl --user -u "inkleberry@$instance.service" -n 50 --no-pager
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,power.draw \
  --format=csv
```

| Signal | Operator response |
| --- | --- |
| Readiness non-200, process failure or restart growth | Check unit state and startup logs; compare release/model/GPU identities. Do not repeatedly reset a failing unit without diagnosis. |
| Sustained queue/principal saturation or HTTP 429 | Apply client concurrency/backoff; do not increase limits blindly. Limits include retained cleanup/draining work. |
| Provider/notification failures or persistent unready state | Preserve lifecycle IDs, reason/close status and supervisor logs. Confirm cleanup; use reviewed process restart policy rather than force-freeing handles. |
| Deadline/backpressure growth or aborted streams | Separate intentional cancellation from ordinary traffic; compare queue, first-output and run histograms and client reader speed. |
| Rising idle RSS/VRAM, descriptors or retained counts | Compare like workloads after warmup and allow cleanup; persistent growth or non-convergence needs investigation. |
| Increasing `ifn_http_observation_dropped_total` | Logging evidence is incomplete. Check sink/collector throughput; observations are bounded best effort, not a durable audit ledger. |

At quiescence, admitted and retired counts should reconcile, queued/active/retained
jobs and retained responses should drain. Counters reset on process restart;
compare deltas within one worker lifetime. A lack of isolated decode timings for
cohorts is not zero throughput: use client wall-clock throughput/latency measurements.

An SSE response that truncates, emits an error, or lacks its normal terminal
sequence is failed even if HTTP headers were 200. Do not execute tool calls from
failed/incomplete turns. Valid text output exhaustion returns `length`; an
incomplete tool turn returns 422 or an SSE error. Unchanged 422 requests should
not be retried automatically. Capacity/unavailability may return 429/503; expiry
may return 504 before headers or abort an already-started stream. Retrying creates
a new request, not durable resume or exactly-once tool execution.

## Stop, recover and roll back

```sh
systemctl --user stop "inkleberry@$instance.service"
# After inspection and approval, start the same verified release again:
systemctl --user start "inkleberry@$instance.service"
# For a reviewed compatible rollback, use the old release and its trusted hash:
"$OLD_RELEASE/share/inkleberry/activate.sh" "$instance" "$OLD_RELEASE" "$OLD_EXPECTED_SUMS"
```

SIGTERM freezes admission and cancels/drains owned work. A clean stop stays stopped.
The supplied unit restarts failures after 5 s with three starts per 10 minutes,
uses a 30 s watchdog and a 75 s stop timeout with control-group termination.
Configuration errors exit 2 and are not restarted. Watchdog/stop escalation is
process supervision, not proof of GPU progress or recovery from a blocked driver.

Retain prior archives, trusted digests, configuration, credentials and models.
Never overwrite an active release. Check old provider extension support before
rollback; v0.1.0 cannot inherit later throughput/refill settings. A deliberate
latency rollback needs a compatible configuration and an explicitly accepted
numerical profile change. See [recovery drills](serving-package.md#isolated-recovery-qualification).
No automatic host/GPU reset or broader platform qualification is implied.
