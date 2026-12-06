# Mini batching — unreleased notes

This describes additions after the v0.1.0 single-stream release. No next version or
release date is assigned. Release acceptance follows the
[candidate checklist](mini-release-checklist.md) and [evidence matrix](release-readiness.md).

## Added

- Optional provider B=2 cohorts with explicit `grouped-mma-v1` arithmetic,
  independent histories, request cancellation and cleanup-gated retirement.
- Opt-in HTTP throughput scheduling, independent JSON/SSE completion and bounded
  FIFO lane refill. HTTP admission remains separate from numerical execution.
- Bounded prompt slices, enabled by default when throughput/refill is selected,
  giving ready decode an opportunity between prompt slices.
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
The mixed-cohort eight-hour campaign stopped early on observation drops; its
[diagnosis](validation/observation-contention-2026-12-06.md) records the focused fix.
A passing rerun and final candidate capacity/artifact acceptance remain pending;
the earlier singleton endurance pass is separate.
Known task failures and cross-device numerical differences remain documented in
the readiness matrix. No Inkling-2-Small or RAM-backed expert execution is added.
