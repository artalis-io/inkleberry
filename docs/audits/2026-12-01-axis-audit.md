# Serving and inference axis audit — 1 December 2026

Reviewed PR #44 at `8a3306597aff4e0f1bd2d0ae3e9e9549f072eab8`, against
`5cc9984c1c1db62db85caac15c1ad180f19f2653`. Applied the map/trace/ownership/
backpressure method from `../keel/.claude/skills/axis-audit/SKILL.md`, inspected
at Keel checkout `10fad338355998829987d9dd51244799fd4ef087`. Its networking-specific
checklist is adapted to Inkleberry's own axes; the vendored runtime dependency
remains Keel **3.6.0**, commit `bedc7c63b9cb8f41ef56271981c33661e6aff804`.
No dependency upgrade or vendor edits are part of this review.

## Architecture map

| Axis / owner | Seam and implementation | Boundaries verified |
| --- | --- | --- |
| Model execution | `ifn_infer_api_v1` in `include/ifn_infer.h`; `src/infer*.c` and engine/CUDA below | No HTTP, Keel, queue or worker-thread policy in inference. Existing single-active-run limits remain explicit. |
| Scheduling and lifetime | `include/serving/ifn_serving.h`, `src/serving/core.c` | Injected provider table, clock, notification and allocator. No JSON, socket, Keel or model-private dependencies. Private pthread lifetime mutex is an honest POSIX implementation constraint. |
| HTTP protocol | `include/serving/ifn_http.h`, `src/serving/http/server.c` | Typed lifecycle and generic transport; bounded yyjson parsing/owned inputs; no concrete network/event handles. |
| Model tool encoding | `include/serving/ifn_tools.h`, `src/serving/tools/inkling.c` | Independent model codec, no provider execution, network or scheduler operations. |
| Transport | `ifn_transport_api_v1` in `include/serving/ifn_transport.h` | Replaceable create/run/begin/write/finish/progress/pending/abort/wake interface. IDs carry slot and generation; no Keel objects escape. |
| Keel adapter | `src/serving/transports/keel/transport.c` | Owns Keel server, body readers, async operations, response slots, wakeup and timer. No JSON/model/scheduler execution. |
| Composition | `examples/serve.c` and helpers, canonical Make source groups | Selects provider/transport/tool adapter and owns threads, dynamic loading and logs. Optional archives are separate from inference and amalgamation. |
| Qualification | `test/phase_benchmark.c`, `tools/precision_tradeoff.py` | Measurement and grading consume APIs; do not inject precision selection, performance timers or grading into serving/runtime policy. |

`make serving-boundary-check` guards the generic/adaptor separation with mutation
tests. This is a lexical guard, not a general C parser or proof about indirect calls.

## Traced paths

1. **Readiness input:** Keel epoll/kqueue reports input to its connection driver;
   `conn_read` and common header/body ingestion reach the adapter's
   `ifn_keel_body_create` / `ifn_keel_body_data`. The body is bounded by configuration.
   `ifn_keel_request` reserves a generation-tagged slot and suspends the connection
   before invoking the generic request callback. HTTP parsing copies admitted
   input into an owned envelope. Dispatch hands it to the caller-owned worker;
   `ifn_serving_worker_step` invokes the negotiated provider.
2. **Completion input/accept:** Keel's `kl_comp_post_accept`, `kl_comp_post_recv`
   and completion stream driver own operations and buffers until retirement.
   Common connection ingestion reaches the same body-reader and adapter callback.
   No completion, CQE, native socket or rearming concept crosses the generic seam.
   Readiness is notification followed by I/O; completion reports submitted I/O.
3. **Output/backpressure:** provider callbacks copy bounded events into the
   preallocated serving ring. `ifn_http_pump` encodes frames and calls generic
   `write`. `ifn_keel_write` translates `kl_http_response_stream_try_write` into
   all-buffer acceptance, zero-byte blocked, too-large, closed or error. A blocked
   frame is retained and retried only after writable/tick; an error aborts rather
   than replaying bytes. Both Keel output drivers own their queues; completion
   submission alone is not progress. `stream_pending` includes drain and completion
   queues. The adapter's accepted-wire-minus-pending metric refreshes the HTTP
   stall clock only when bytes leave those queues, not when inference emits them.
4. **Finish/close:** `finish` marks the response finishing; the adapter waits for
   queued output and the terminal chunk to drain before `kl_async_complete`.
   `ifn_keel_retired` invalidates the response ID before the generic closed
   callback. Disconnect/deadline invokes `kl_async_cancel`; HTTP cancellation is
   forwarded to the serving job, whose request pointer is protected by its lifetime
   mutex. The worker clears that pointer before closing it. The HTTP response and
   native request retire independently; a recycled response cannot redirect a
   stale cancellation or write. Bounded shutdown requests cancellation and drains;
   it does not pretend an in-flight kernel is preemptible.

## Findings and compatibility

No new cross-layer leak was confirmed. A **Medium completion-backend qualification
gap (AX44-1)** was reproduced in allocation-fault recovery over pollcomp:

- Ordinary and tool allocation-fault HTTP tests cause the server loop to return
  an error; the test host aborts at `test/serving_http_host.c:417`. Subsequent
  health checks are refused. This differs from default readiness recovery.
- The full macOS pollcomp run reports 3 failures and 10 errors across 40 tests;
  many errors are follow-on connection refusals after those server exits. A
  focused FIN + allocation-fault rerun reports 2 failures and 9 follow-on errors.
  No ASan/UBSan memory diagnostic appeared. The root cause in Keel versus its
  adapter is not yet established; these results do not prove memory corruption.
- **Rejected cancellation-defect candidate:**
  `test_fin_behind_unread_pipeline_cancels_active_work` also reports no native
  cancellation. However, `vendor/keel/src/event_pollcomp.c:50` advertises prompt
  hangup capability only on Linux, and `include/keel/http_server.h:71` plus
  `src/protocols/http/async.c:36` explicitly document best-effort peek detection
  elsewhere. A FIN behind unread bytes is then invisible until the finite
  operation deadline. That test's prompt-hangup assertions are too strong for
  macOS pollcomp; this is a capability-sensitive test/qualification limitation,
  not an undisclosed cancellation regression. Inkleberry sets finite deadlines
  and already describes this fallback in `docs/serving-contract.md`.

Linux GCC 13 ASan/UBSan control on `core` confirms the distinction:

- Default epoll: the complete HTTP target passed, including all 40 socket tests,
  three qualification tests, fake-transport tests and startup-OOM ownership tests.
- Portable pollcomp: 40 socket tests produced 4 failures and 10 errors. The two
  allocation-fault exits reproduce AX44-1. FIN-behind-unread-input passes here,
  consistent with the advertised Linux hangup capability.
- **AX44-2 (Medium, completion observation conformance):** pollcomp also fails
  `test_metrics_cancelled_native_work_survives_transport_retirement` (completed
  count 2 versus expected 1) and
  `test_request_observations_correlate_success_errors_and_exclude_payloads`
  (expected terminal outcome categories are missing). Both recur in a focused
  run alongside FIN and ordinary allocation faults: 4 tests, 3 failures and 9
  follow-on errors. Separate test-server processes prevent the allocation-fault
  exit from explaining these other tests' failures. Root cause is not yet
  established; do not infer duplicate model execution solely from a counter.

The smallest next step is to isolate resource-exhaustion recovery and compare the
pinned readiness/completion paths. Keep hangup tests capability-aware, adding a
bounded-deadline assertion for weaker platforms rather than promising identical
notification timing. Do not silently switch event models or suppress OOM failures.

The production/benchmark defaults use readiness; PR #44 changes no serving or
vendor code. This existing optional-backend gap does not invalidate its native
precision results. The grading-output allocation issue is fixed in the
[C audit](2026-12-01-c-audit.md). No broad refactor or new hierarchy is warranted.

| Combination | Evidence / qualification boundary |
| --- | --- |
| macOS / kqueue / Keel adapter | Existing full HTTP ASan/UBSan checks passed in PR #44 validation. |
| macOS / portable pollcomp / Keel adapter | Built and exercised under ASan/UBSan, but failed the contracts in AX44-1. Not qualified; not a test of io_uring/IOCP kernel behavior. |
| Linux / epoll / Keel adapter | Fresh full CPU HTTP target passed under GCC ASan/UBSan on `core`; earlier RTX HTTP qualification remains separate. |
| Linux / pollcomp / Keel adapter | Built/executed under GCC ASan/UBSan; allocation recovery and metrics/observation contracts fail (AX44-1/2). Prompt FIN detection passes. Not qualified. |
| Linux / io_uring | Vendored implementation inspected read-only; not executed or newly qualified in this pass. |
| Windows / select or IOCP | Inference-host portability does not imply Windows serving support. Current serving core is explicitly POSIX; not qualified. |
| Fake transport / generic HTTP | Existing independently linked fake transport exercises blocked writes, partial failures, accepted-without-drain and stale/lifetime behavior without Keel. |

The generic interface deliberately describes a bounded HTTP response lifecycle;
replacing Keel does not require changing model mathematics or the worker queue.
The current adapter assumes HTTP/1.1 chunk framing when counting accepted wire
bytes. That is contained inside the adapter and must be revisited before adding
HTTP/2/3 there; it is not a claim that those transports are qualified today.
Future transports must preserve copied-buffer ownership, exactly-one closure,
generation checks, truthful progress, cancellation and loop affinity. No network
stack or event-backend type belongs in the inference ABI.

## Execution and follow-up

- `make audit-check`, `make lint`, boundary/dependency mutation checks: passed.
- Existing fake-transport and readiness HTTP tests are covered by the latest
  PR #44 ASan/UBSan host check; no new GPU execution was required.
- Portable completion HTTP ASan/UBSan command:

```sh
BACKEND=pollcomp make BUILD_DIR=.build/axis-pollcomp \
  HOST_STATIC=.build/axis-pollcomp/libinkleberry-codec.a \
  CC=/opt/homebrew/opt/llvm/bin/clang \
  CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' \
  LDFLAGS='-fsanitize=address,undefined' serving-http-check
```

The completion run built successfully but failed as recorded in AX44-1. Its log
is `/tmp/ifn-pr44-axis-pollcomp.log`; the focused reproduction is
`/tmp/ifn-pr44-axis-pollcomp-repro.log`. Isolated objects avoid mixing sanitizer
flags or event backends with the ordinary build.

First isolate AX44-1/2 and align capability-sensitive tests before offering
completion transports. The next product
qualification is the held-out semantic workload through the actual
persistent HTTP/SSE server with the selected NVFP4 profile, including recovery
probes after cancellation and scope changes. That bridges native task evidence
and serving behavior without changing kernels, defaults or goldens. Native
io_uring or a new transport should receive its own lifecycle qualification if it
becomes a supported deployment option.

GitHub issue creation returned HTTP 410 because repository issues are disabled;
AX44-1 remains tracked here. No repository setting was changed.

Linux controls use the same source archive's unchanged serving/vendor files in
`/data/scratch/ifn-pr44-audit-20261201`, isolated `BUILD_DIR=.build/axis-epoll`
and `.build/axis-pollcomp`, matching `HOST_STATIC` paths, `CC=gcc`, the same
ASan/UBSan flags above, and `make -j4 serving-http-check`. Set `BACKEND=pollcomp`
only for the latter. Logs are `axis-epoll-linux.log`, `axis-pollcomp-linux.log`
and `axis-pollcomp-linux-repro.log` in that external directory. No GPU or installed
inference services were used. Mac readiness control additionally reran the FIN,
ordinary allocation-fault and tool allocation-fault tests: 3/3 passed.
