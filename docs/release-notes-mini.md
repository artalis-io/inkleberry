# Inkleberry Finn v0.2.0

Version **0.2.0** is the Mini batching release. This describes additions after
v0.1.0. Exact released archive identities and executed acceptance results are
recorded in the [release qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json).
Release acceptance follows the
[candidate checklist](mini-release-checklist.md) and [evidence matrix](release-readiness.md).

Reviewed against runtime merge `bbc84e8b659a8cee31d60fb33ff205cc5737a681` on
7 December 2026; later version/packaging metadata does not change model arithmetic.

## Added

- Optional provider B=2 cohorts with explicit `grouped-mma-v1` arithmetic,
  independent histories, request cancellation and cleanup-gated retirement.
- Opt-in HTTP throughput scheduling, independent JSON/SSE completion and bounded
  FIFO lane refill. HTTP admission remains separate from numerical execution.
- Bounded prompt slices, enabled by default when throughput/refill is selected,
  giving ready decode an opportunity between prompt slices.
- Throughput, refill and prompt-slice metrics alongside existing authenticated
  metrics and payload-free request lifecycle records.
- Extended lifecycle verification and regression coverage for cancellation,
  retained cleanup, generation reuse, pending prefill and shutdown composition.

## Fixed

- A request requiring artifact verification is rejected when its model was not
  opened with verification enabled.
- Completion IDs include the existing server namespace, preventing the previous
  process-local generation collision across separately namespaced servers.
- The diagnostics observer no longer rejects available queue capacity because its
  writer owns the wait mutex. Genuine full-queue pressure still drops observations;
  callbacks remain bounded and perform no log I/O.
- Equal-duration transport/serving timers now preserve deadline ordering despite
  integer-millisecond rounding. Overflow is rejected before admission. This does
  not extend the serving budget or provide hard real-time GPU preemption.
- The service configuration example omits disabled refill instead of supplying
  the explicit zero rejected by the existing numeric parser.

## Compatibility and defaults

- Latency/singleton remains the default. AR remains the default decode mode;
  singleton speculation and HTTP prefix reuse remain explicit choices.
- Throughput requires greedy AR and disabled prefix reuse. The request keeps its
  selected numerical profile even when no peer is active. Legacy singleton token
  goldens are not replaced with grouped-profile goldens.
- Refill is off by default. With refill enabled, prompt slices default on;
  explicitly setting `INKLEBERRY_SERVE_PREFILL_SLICES=0` restores synchronous
  admission. Missing required extensions fail closed instead of falling back.
- The ABI remains major version 1 with optional negotiated extensions. Retain the
  previous package and verify its supported extensions/configuration before rollback.
- Model files, credentials, CUDA/driver installation and external access control
  remain outside release artifacts. Keel stays pinned behind the transport adapter.

## Qualification and limits

Scoped RTX receipts cover native grouped execution, provider/HTTP lifecycle,
long outputs, refill and bounded prompt admission. Native wider cohorts and
speculative experiments do not establish HTTP support for either.
The first mixed-cohort campaign stopped early on observation drops. Its rerun
completed eight hours with no drops but failed independent grading on 37 deadline
classifications. Both failures remain recorded. The [timer fix](deadline-timer-ordering.md)
passed CPU/socket, sanitizer and formal checks. The corrected eight-hour run
[passed](validation/cohort-endurance-2026-12-07.md): 7,146 admitted/retired, zero
drops, all 340 deadline injections correctly classified, and successful hsctl
restoration recorded. See the [campaign timeline](mini-release-checklist.md#endurance-and-revision-reconciliation).
Capacity, installed-artifact and recovery claims are bounded by the accompanying
release qualification record; the earlier singleton endurance pass is separate.
Known task failures and cross-device numerical differences remain documented in
the readiness matrix. No Inkling-2-Small or RAM-backed expert execution is added.
