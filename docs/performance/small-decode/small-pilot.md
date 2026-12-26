# Inkling 2 Small internal pilot on core-1

**Scope** — isolated testing on the two reserved RTX PRO 6000 Max-Q GPUs of
`rtx-85b4`. Small remains experimental. Do not assign a live route, grant
external access, or replace a fleet service from this runbook.

The [HS integration handover](hs-integration-handover.md) tracks work
required before a managed deployment. The isolated pilot is accepted
for the recorded hardware and binaries. The **250 ms p95 maximum stream
gap objective remains open**. The authenticated runs measured 495.13 ms
on throughput and 277.44 ms on interactive. Keep scheduling and kernels
frozen during integration unless a reproducible defect requires a fix.

The deployment instructions below apply to paired text. For images use
the [separate singleton profile](../../serving-vision.md#small-singleton-pilot).
Reserve both GPUs in either case.

## Deployment profile

Use one worker, one prepared session and two independent greedy text
requests. The pilot defaults to the [two-layer throughput control](provider-gateway.md).
Build from source with `bash experimental/small/build.sh resident s2 throughput`.
Verify each rebuilt artifact before use. The hashes below identify the
original qualification binaries. Select the interactive experiment by replacing only the provider
library at process start. Never switch a loaded worker in place.

| Setting | Required value |
| --- | --- |
| Alias | `inkling-small` |
| Arithmetic | `small-bf16-nvfp4x4-review-v1`, original checkpoint |
| Host SHA-256 | `f17a07c0998ccc620818b72a42b8adfefbfb0b66e5062bb2b9d6d7fbdcbbe61f` |
| Throughput control | `59f36569c7fe6707c03f261684814ef8c836414388cbbb544cbd38fbc4071dd4` |
| Interactive experiment | `2b2647b110af00ec52e0d3abb6741fc7978c0b193c787b8c2313b6b99494a9d6` |
| Backend | Gateway-managed, literal 127.0.0.1, dynamically allocated private port |
| HTTP policy | throughput, refill 1, caller prefill slices 0, cohort wait 100 ms |
| Maximums | 8,192 input and 512 generated tokens per request within configured context |
| Admission | Two active requests, enforce principal and service limits through HS |
| Checkpoint | `inkling-2-small-885d78bfca61`, pinned manifest, immutable while mapped |

The interactive name describes the provider schedule. It does **not** set
the HTTP policy to latency. Both builds use the same throughput HTTP mode.
The installed service and all sibling libraries must match their manifests.
A rebuilt binary gets a new identity and requires qualification.

## Start and verify the isolated lab

1. Confirm the reservation for both UUIDs, exclusive GPU lock, service state,
   free host RAM and disk. Stop if another workload owns either card. Keep
   the lock through teardown. Use the existing GPU preflight from the
   [provider lab](provider-interleave.md#reproduction) on both cards.
   Treat 93,930 and 95,248 MiB as observed **drained** usage. Budget for
   startup and transient allocations separately. The mapped checkpoint
   alone spans about 363 GiB. Never co-load Mini for rollback.
2. Use absolute paths to the service, selected provider, model, manifest
   and qualification scripts. Verify the pinned hashes from the evidence
   before executing. The fixture derives the expected tokenizer and
   aggregate weight digests from the manifest. Run on Linux as an
   unprivileged user with util-linux, iproute2, unprivileged user
   namespaces and the installed HS gateway and hs-metrics group.
3. Put the gateway, provider and trusted test driver inside one fresh
   network namespace. The [launcher](../../../test/small_persistent/private_network.sh)
   maps only the invoking UID and GID. The inner GID has the number HS
   uses for its monitor writer. This grants no new host group membership.
   It enables loopback, drops capabilities, requires no-new-privileges
   and aborts unless the network namespace differs from the parent and
   has only loopback. Never fall back to ordinary host loopback.
4. From an empty private output directory, under the reservation, run the
   following. The harness creates temporary policies, keys and an isolated
   HS_ROOT and destroys them at exit. Keep raw logs private.

```bash
set -euo pipefail
umask 077
timeout -k 120s 9h bash "$p/private_network.sh" python3 -Bu "$p/http_gateway.py" \
    "$host" "$provider" "$MODEL" "$pins" --endurance >http.log 2>http.err
python3 -B "$p/http_reconcile.py" . >reconciliation.json
sha256sum http.log http.err gateway.log reconciliation.json >evidence.sha256
```

5. While running, verify the host and worker network namespace IDs differ.
   Confirm the worker and gateway share the new namespace, both listen on
   IPv4 loopback only, and the same ports are unavailable to clients in
   the parent namespace. Verify successful discovery and authenticated
   streaming inside the namespace. Require rejected missing and invalid
   credentials, forbidden aliases, overload and a fresh HS monitor at drain.
   A direct socket inside the trusted namespace bypasses HS. Exclude other
   applications and untrusted code from it. The lab has no external ingress.

## Stop, recover and retain evidence

- Stop admitting work on missing telemetry, output mismatch, persistent
  memory growth, dropped observations, a cleanup error or a poisoned
  worker. Preserve request IDs and the last known disposition. Do not retry
  an already streamed request transparently. An unfinished test stays failed.
- Drain through HS and allow normal retirement. On terminal device errors
  reap the entire failed process. Verify both GPUs released their memory
  and no other owner appeared. Refuse reload on unresolved device errors.
  A device reset requires a separate operator procedure.
- Start the pinned control in a fresh namespace and process. Recheck
  discovery, authorization, exact replay, two-stream overlap, cancellation,
  complete retirement and a fresh monitor before reopening internal traffic.
  If recovery fails, remain drained. Never infer success from process startup.
- Check both GPUs and pre-run service states on exit, including failure.
  Preserve binary hashes, exit status, namespace evidence, raw logs,
  reconciliation and checksums outside the source tree. Verify the copy
  independently. A passing run qualifies only the recorded configuration.

## HS workstream gates

At [hsctl e2fb648](https://github.com/herdingsparks/hsctl/blob/e2fb648917e74cf52e0b104dfc90d92b6651a58c/commands/switch.ts)
the switch preflight accepts vLLM, SGLang, ExLlamaV3 and llama.cpp.
The node's `scripts/infer.sh` at `58f84d333e379fb006a1f2b2ffe08738d9e747f6`
also lacks an Inkleberry backend. Do not label the runtime as another
engine. The local HS-schema capacity fixture proves overlapping work
only. HS must implement artifact validation, native recipes for both
models, measured admission, a restricted authenticated gateway ingress
and service-level network isolation before onboarding real clients.

The controller keeps an in-memory ledger and reports an interrupted
operation. Repeating the command cannot resume that transaction.
Require durable intent, exclusive ownership, recorded job IDs, reconciliation
of unknown outcomes and restart-safe rollback before exercising a real
Mini → Small → Mini switch. Test supervisor loss after drain, after stop,
during load and between readiness and route publication. Require exactly
one active owner, no stale routes, no duplicated jobs, and a fresh health
and capacity check before restoring access.

The unchanged hsctl fixture with Hull 0.30.3 ran against isolated SSH
nodes and simulated model services. It passed 191/193 checks initially.
One status read exceeded the fixture's shortened one-second deadline,
failing two assertions. An unchanged rerun passed 193/193. This covers
controller behavior with simulated services. Real switching, durable
recovery and physical device loss remain unqualified.

## Architecture and lifecycle review

- `src/infer/small/batch.h` owns membership and tickets. Initial
  interleaving is build-time opt-in on the ticketed path only. The first
  member can emit additional text before begin returns. Owners must keep
  both callback contexts live. Stale generations cannot retire a reused
  slot. Terminal publication precedes physical retirement.
- `test/small_persistent/worker.c` installs stack-scoped callbacks only
  during synchronous admission. `borrow.h` exchanges histories around a
  joined decode and restores scan state before propagating errors. A
  cancellation cannot interrupt a borrowed peer midway. The latency cost
  includes waiting for the current safe boundary.
- On a native failure the batch and session fail closed. Close retains
  attachments on failure. Process replacement is the recovery boundary.
  The [injected failure drill](provider-gateway.md#gateway-and-recovery-drills)
  exercised this path with a private supervisor.
- Charge the shared weights and expert cache once, private KV and
  convolution histories twice and pinned staging against both host and
  pin budgets. The child does not allocate another pair of GPU histories.
  File-backed RSS, anonymous growth and swap are separate signals.
  Drained observations cannot bound peak driver allocations or prove
  absence of leaks over an arbitrary service lifetime.
