# Herding Sparks integration handover — Inkling 2 Mini and Small

**Owner** — HS node runtime, gateway and hsctl maintainers. **Target** —
internal core-1 pilot only. This is the integration contract for a future
HS change. It grants no permission to alter a live assignment.

Inkleberry owns numerical execution, request lifecycle and private HTTP
serving. HS owns runtime installation, model selection, credentials,
authorization, quotas, audit, resource admission and process supervision.
See the [accepted pilot](small-pilot.md) for hashes and the
[measured limits](provider-gateway.md#interactive-gateway-endurance-2021-december-2026).
No scheduler or kernel tuning is part of this handover.

## Deployment profiles

Pin one source-built `inkleberry-serve` executable for the node and launch
one worker per assignment. HS renders the following positional arguments
from the chosen recipe, with verified absolute paths and a private port.

| Recipe | Arguments after the executable | HTTP model | GPU reservation | Readiness workload |
| --- | --- | --- | --- | --- |
| Mini latency | `MINI_DIR libinkleberry_backend.so.1 PORT ar` | `inkling-mini` | One GPU | One complete text stream |
| Small throughput | `SMALL_DIR libinkleberry-small.so PORT small` | `inkling-small` | Two ordered GPUs | Two overlapping text streams and refill |

The interactive Small variant pins a different provider build under the
same alias. Store that digest with the schedule. Render a fresh environment
for each launch. Set `CUDA_VISIBLE_DEVICES`, `INKLEBERRY_TOKENIZER_SHA256`
and `INKLEBERRY_WEIGHTS_SHA256` for the selected checkpoint and reservation.
For both recipes set `INKLEBERRY_SERVE_MODE=gateway-managed` and
`INKLEBERRY_SERVE_BIND_ADDRESS=127.0.0.1` inside the isolated namespace.
HS must validate both settings before launch and verify the actual
listener and namespace before routing. The [positional CLI](../../../apps/serve/serve.c)
checks gateway mode for Small only. Positional Mini `ar` ignores both
settings, defaults to loopback and accepts keyless requests.

Omit backend API keys and key files only inside this trusted namespace. Use the [profile settings](../../../README.md#switch-models-at-startup)
without the standalone credentials. Clear Small's throughput and refill
settings when returning to Mini.

The HTTP model name selects an HS route. Each Inkleberry process loads
one provider at startup, reports readiness, executes and retires requests,
and drains on shutdown. HS stops routing new work, coordinates drain,
reaps the worker, verifies reclamation and publishes the replacement.
A terminal GPU failure requires process replacement. Never replay a
partially delivered stream automatically.

The [replacement exercise](../../../test/small_persistent/http_replace.py)
used a shared executable and an isolated gateway. Actual hsctl switching
and durable supervisor recovery remain HS acceptance work.

## 1. Register and provision a native backend

- Add an explicit Inkleberry backend to [hsctl switch preflight](https://github.com/herdingsparks/hsctl/blob/e2fb648917e74cf52e0b104dfc90d92b6651a58c/commands/switch.ts)
  and the [node recipe and renderer](https://github.com/herdingsparks/herding-sparks/blob/58f84d333e379fb006a1f2b2ffe08738d9e747f6/scripts/infer.sh).
  Validate Mini and Small as distinct recipes. Reject missing artifacts,
  unknown profiles and unsupported node classes before drain.
- Stage a versioned immutable runtime containing the server, selected
  provider and its dependencies. Include the frame, staging and persistent
  libraries for Small. Verify every digest
  and loader path before selection. Keep the last accepted Mini runtime,
  model, policy and route revision available for rollback. Never install
  the fault-injection library or timing build as a serving artifact.
- Provision the original checkpoint out of band. Validate the manifest,
  tokenizer, aggregate weight digest and immutable model path. Use the
  [pilot launch contract](provider-gateway.md) with an explicit private
  port. Small currently uses the positional experimental host interface.
  The packaged Mini CLI cannot substitute for it.
- Generate separate, immutable deployment identities for the two-layer
  **throughput default** and the explicit **interactive opt-in**. Record
  the choice in the service definition, capacity evidence and switch log.
  Both use HTTP throughput mode, a 100 ms join window, refill enabled and
  caller slicing disabled. Reject an unknown choice. Never select one
  based on load or silently promote a newly built library.

## 2. Establish the trust boundary before listening

Create a private network namespace owned by the supervisor. Place only
the gateway and its trusted backend inside it. Give ordinary applications
access solely to authenticated HS ingress. The lab has loopback alone.
For external-to-namespace clients HS needs a separately tested ingress
path, for example an inherited gateway listener or supervised relay
restricted to the authenticated gateway port. Never forward the backend
port. The gateway must strip client credentials before forwarding.

Require a fresh namespace on restart, fail closed if isolation setup fails,
drop privileges and prevent unintended processes from joining. Verify
namespace identities, listener ownership, loopback addresses and absence
of other listeners before exposing ingress. From a separate unprivileged
client verify direct backend access fails, missing and invalid credentials
are rejected, unauthorized model and quota violations do not reach the
worker, and authorized regular and streaming requests succeed. Confirm
disconnects retire work. Repeat after switch, rollback and restart.
The [lab launcher](../../../test/small_persistent/private_network.sh)
demonstrates isolation for a trusted harness. It does not configure fleet
services or establish client ingress.

## 3. Admit resources and prove readiness

1. Acquire the node transition lock and reserve the union of GPU UUIDs
   for the old and new profiles through commit or rollback. Record topology, free RAM, storage, pinned-memory
   allowance and conflicting reservations. Refuse an overlapping owner.
   Do not assume the measured drained VRAM is a peak reservation.
2. Run the existing resource planner and admit the complete host, pin
   and per-device budgets together. For Small, enforce 8,192 input and 512 generated tokens per request
   within the configured total context, with at most two active requests.
   Mini latency runs one active request. Enforce
   HS admission independently of model limits.
3. After the old process has exited and memory is reclaimed, start the
   candidate privately. Require readiness, correct model discovery,
   expected execution profile, a deterministic answer and the
   profile-specific streaming probe above. Verify cancellation, replay and clean drain. Obtain real HS
   capacity evidence bound to this exact node and definition before
   publication. The fixture's synthetic capacity record must never enter
   the live policy store.
4. Test overload, policy denial, first text, stream continuity, queue
   depth, active and retained work, dropped observations, retirement,
   monitor freshness and both GPU allocations. Compare equivalent
   workloads. The interactive p95 maximum peer gap was 277.44 ms.
   **250 ms is an open performance objective**, not a pilot admission gate.

## 4. Exercise actual hsctl switching and durable recovery

Use a reserved isolated node and test principals. Run actual
`hsctl node switch` with reviewed native recipe IDs in **both** directions
after dry-run preflight. Record the exact argv minus secrets. The current
backend allowlists make a working command unavailable. Do not emulate
Inkleberry using a supported engine label.

| Durable phase | Required observation before advancing | Restart action |
| --- | --- | --- |
| Prepared | Provisioned artifacts, prior service and route snapshot, capacity evidence, exclusive owner | Recheck identities and abort unchanged on drift |
| Draining | HS denies new admissions and all prior work retires | Verify drain state again and wait or hold |
| Old stopped | Old process reaped, GPU reservations and allocations released | Reconcile unit and GPU ownership before any start |
| Candidate private | Correct process identity, isolated listeners, health and capacity probes passed | Reprobe or reap a failed candidate |
| Published | Exactly one expected route revision and authenticated replay | Read back route and boot selection before reopening |
| Complete | Client checks passed and transaction recorded | Permit a new transition only after reconciliation |

Persist intent before each side effect and its observed outcome afterward
in durable storage surviving supervisor and node restart. Include operation
ID, owner generation, previous and target identities, drain scope, route
revision and bridge job IDs. Use atomic replacement and durable writes.
An in-memory ledger or a marker under /run alone is insufficient. On an
unknown reply, reconcile the existing job, service and gateway states
before retrying. Hold the drain on uncertainty or loss of exclusive
ownership. Never replay a partly delivered generation automatically.

Inject interruption before and after each phase, including a lost bridge
reply, supervisor termination during load and restart after route commit
before acknowledgement. Exercise Mini → Small → Mini and a failed Small
candidate returning to Mini. Require no duplicate jobs, no double GPU
ownership, no stale routes and deterministic completion or a documented
drained state requiring intervention.

## 5. Roll back and collect evidence

Drain, retire, reap and confirm both GPUs returned to the recorded idle
baseline. Record process ownership as well as memory. Stop for operator
review on persistent allocations, a lost device or an unknown process.
Never reset a shared GPU automatically. Recreate the prior namespace and
pinned runtime, repeat readiness and admission checks and restore the
previous route only after verified health. Preserve failed transaction
records and sanitized audit events.

Return signed HS revisions, recipe and artifact digests, redacted switch
commands, restart and interruption timelines, per-GPU reclamation samples,
policy and monitor results and independent client transcripts. Require an
HS reviewer to approve these gates before connecting Hull Forge or
Citation Kane. Physical device-loss recovery remains a separate exercise.
