# Request observability qualification — 30 November 2026

## Scope and architecture

Qualified source `3859d447f245b982cc6b17275e76ce21095fd6db`. Later changes
only improve qualification relay correlation, test contention tolerance, sanitizer
coverage and this report. Kernels, sampling and golden sequences are unchanged.
See [the design](../design/request-observability.md) for ownership and field semantics.

The generic serving core supplies an optional retirement callback. HTTP translates
lifecycle state into bounded, payload-free observations. A replaceable callback
receives those observations; the CLI supplies a bounded JSONL sink. Keel has no
logging policy and inference has no HTTP or logging dependency.

## Executed checks

- Full host checks, installed-consumer contracts, source release/extraction and
  reference-free checks passed.
- 39 real-socket HTTP tests passed, including concurrent IDs, cancellation,
  deadlines, authentication rejection, privacy and dropped observations.
- Core retirement, OOM allocation boundaries, alternative transport, logger
  pressure and blocked-output shutdown tests passed.
- ASan/UBSan with LLVM 22 and modular/amalgamated fuzz smoke passed locally.
- Linux Clang 18 ThreadSanitizer passed core, HTTP, alternative transport, OOM
  and logging checks on core-1. The final contention-tolerant logging test was
  rerun under TSan and ASan/UBSan.
- Installed OpenAI SDK 6.26.0 checks passed, including APIError.requestID and
  collected response._request_id. Seven SSH relay tests passed.
- Formatting, architecture boundaries and repository audits passed.

## Native execution on core-1

One RTX PRO 6000 Blackwell Max-Q ran the native AR provider with Inkling 2 Mini,
loaded once. The provider SHA-256 was
`122abe0e48785cb0610e6f52ce5c1ab2d9653ae98dfc4cd7c0a62413a13ba748`.
The CLI binary SHA-256 and whitelisted records are in the
[machine-readable report](request-observability-2026-11-30.json).

The final nine-request cohort exercised streaming and collected output limits,
streaming and collected incomplete tool generation, successful tool recovery,
ordinary arithmetic, unknown-model rejection, pre-header cancellation and
post-output cancellation. It produced eight admitted/finished pairs and one
pre-admission rejection: 17 records, nine unique IDs, zero duplicate terminals
and zero observer drops. All eight client-received IDs matched; pre-header
cancellation could only be correlated from the server record. Both cancellations
finished native cleanup. Privacy markers and credentials were absent.

Two earlier harness attempts are retained separately: the SSH relay initially
dropped request IDs, and its own authentication rejection could not test the
backend's authentication response. The final cohort followed seven requests in
the same model process; the complete process emitted 31 records. Native rejection
coverage here is unknown-model rejection; direct CPU tests cover authentication.

The owned server exited zero and its GPU returned to 2 MiB usage. The other GPU
remained idle at 26 MiB. No existing inference service was stopped.

## Limits

These are best-effort diagnostics, not durable audit records. A full or contended
sink drops observations and increments a fixed-cardinality metric. First-response
time means transport acceptance, not peer receipt or client TTFT. A configured
build label is not cryptographic attestation. No throughput improvement or
cross-architecture numerical claim follows from this test. GitHub checks were
still queued when this report was prepared; local results do not replace CI.
