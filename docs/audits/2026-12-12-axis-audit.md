# Inkleberry architecture axis audit — 12 December 2026

Reviewed candidate `183eaf816b303727a2bdb7cea9b083e52e1c3939` with the
[previous axis map](2026-12-06-axis-audit.md) and the checklist in Keel at
`10fad338355998829987d9dd51244799fd4ef087`. Scope is Inkleberry. The
existing instruction to avoid pollcomp applies.

[PR #150](https://github.com/artalis-io/inkleberry/pull/150) merged as
`15ba92a8241da2f46c0999861d4cd9a9d1f05762` after 19 hosted checks passed.
The merged tree matched the reviewed candidate exactly.

## Boundaries and execution paths

| Owner | Boundary reviewed |
| --- | --- |
| Process composition | [Server composition](../../apps/serve/serve.c) selects the concrete transport, worker, verified checkpoint, image policy, and authorization. |
| Transport | [Transport table](../../include/serving/ifn_transport.h) exposes opaque response IDs, callback events and copied writes. [Keel adapter](../../src/serving/transports/keel/transport.c) owns async response storage, body-reader callbacks, native timer translation and wake integration. |
| Protocol and media preparation | [HTTP protocol](../../src/serving/http/server.c) admits bounded envelopes. [Inkling tool and image adapter](../../src/serving/tools/inkling.c) owns template-specific rules and the typed handoff. [Codec](../../src/serving/media/image.c) knows PNG/JPEG and geometry limits without depending on Keel or the GPU. |
| Scheduling | [Serving core](../../src/serving/core.c) owns admission, dispatch, cancellation and terminal result publication. It calls a generic preparation callback and the public provider table. |
| Numerical execution | [Vision request handling](../../src/infer/infer_vision.c) consumes typed records. [Engine attachment](../../src/engine/engine_vision_session.c) controls encoder execution, copy and retirement through CUDA-facing internals. |

1. On the readiness path the selected adapter accepts through Keel. Its
   `ifn_keel_body_data` accumulates bounded fragments. `ifn_keel_request`
   hands the assembled request and generation-tagged response slot to the
   HTTP protocol. The preparation callback belongs to the worker; it decodes
   images and passes typed spans to the provider.
2. On send, `ifn_keel_write` translates the stream's accepted, blocked,
   limit and closed results. HTTP retains a blocked SSE frame for retry.
   `ifn_keel_progress_bytes` reports accepted wire bytes minus pending
   bytes; it does not infer peer receipt. The adapter handles finishing and
   the final wire drain.
3. On disconnect, the adapter retires its response slot before notifying
   `ifn_http_closed`. The HTTP pump cancels the associated serving job;
   the worker owns provider retirement. The image attachment keeps source
   storage while device completion is uncertain. During drain, the protocol
   closes admission while already accepted work can finish.
4. The fake transport exercises protocol lifetimes without Keel. It is
   useful evidence for a replaceable interface. There is no fresh native
   completion-path qualification in this pass.

## Findings and follow-up

- The image/tools table startup mismatch is a concrete boundary-contract
  defect. See [C1212-1](2026-12-12-c-audit.md#findings). Reject the incomplete
  configuration at the constructor; the companion-table design can stay.
- Metadata probing, base64 decoding and `/tokenize` token rendering are
  bounded but synchronous on the protocol loop. Pixel decode and GPU
  execution are worker-side. The two-Spark text timing does not measure
  readiness or SSE jitter when the vision listener is doing admission work.
  Measure that separately before considering a preparation change.
- The generic HTTP and scheduler layers had no direct Keel, fd, epoll,
  kqueue, io_uring or IOCP dependence in the reviewed paths. The current
  single-owner vision path can queue text behind UHD for about 20 seconds.
  GPU isolation reduced the measured text response time to 0.23 seconds.
  Treat finer same-GPU scheduling as a separate serving policy decision.

## Compatibility

| Configuration | Evidence |
| --- | --- |
| macOS kqueue and fake transport | Host readiness/loopback and transport tests, see the [C audit](2026-12-12-c-audit.md). |
| Linux epoll | Hosted Linux checks and the prior packaged two-Spark run. |
| Linux io_uring and Windows IOCP | Unqualified by this audit. |
| Windows host build | Hosted C SDK checks; no Windows native serving claim. |

The only artifacts of this audit are its reports and the audit index. Runtime
changes for confirmed findings require a follow-up.
