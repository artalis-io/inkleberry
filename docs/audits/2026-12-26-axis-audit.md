# Inference and transport axis review

26 December 2026. **Keep the shipped readiness backends.** Review of
`816e3b5ed723d500adaaa3f28d347d353f33663f` for [PR #182](https://github.com/artalis-io/inkleberry/pull/182).
The sibling Keel axis checklist at `10fad338355998829987d9dd51244799fd4ef087`
guided this review. Execution used Inkleberry's own Keel 3.6.9 pin
`f3dc96c5f37b6d4151e4b79368e0dd5ee95adf9b`. See the [C review](2026-12-26-c-audit.md)
for release blockers and reviewed test and mapping corrections.

## Findings

| Impact | Evidence and consequence | Smallest follow-up |
| --- | --- | --- |
| High for completion teardown | On Darwin pollcomp, the request and tool fault schedules in `test/serving_http.py:750,1018` both end at the worker unbind assertion in `test/serving_http_host.c:612`. The process aborts and later probes cannot connect. | Record active job, worker busy state and terminal delivery at the join boundary. Reproduce in a single allocation-fault case. Keep the unbind guard. |
| Medium for fallback portability | On Darwin both poll and pollcomp failed the cases at `test/serving_http.py:566,582,797`. A waiting request got 504 instead of 200, poisoned-session handling got 504 instead of 503, and the FIN behind unread bytes did not register a cancellation. | Keep these backends outside qualification. Separate the documented best-effort FIN case from the two deadline outcomes and measure disconnect and dispatch order before assigning cause. |
| Resolved in the tested sequence | The earlier [AX1](2026-12-23-axis-audit.md#findings) allowed a stale Keel archive to survive a backend switch. `Makefile:742–750` now records the effective selection. | Retain the switch regression. Inspected archive members changed from pollcomp to poll to kqueue in the same build directory. |

The non-Linux hangup limitation is documented in
`vendor/keel/include/keel/http_server.h:76–84`. It can explain a missed
FIN behind unread input. It does not establish a cause for the unbind
assertion. The pollcomp run reported six failures and ten errors.
The poll run reported four failures. These counts include teardown and
follow-on errors, not independent defect counts.

## Map and execution paths

- **Provider and protocol.** The startup profile in `apps/serve/serve.c`
  selects the provider capabilities. The coordinator parses request bytes
  in `src/serving/http/server.c:779`, validates profile-specific limits
  and transfers owned input only on successful submission at line 1428.
  Token counting finishes before generation. The core in
  `src/serving/core.c:263–334` owns admission and slot generation.
  The public `ifn_transport_api_v1` separates this code from network APIs.
  The source boundary check passed for seven modules/headers. No direct
  event or socket operations surfaced in the coordinator or core.
- **Readiness.** Keel selects `KlSocketProvider` through the event context.
  `vendor/keel/src/event_ctx.c:122–147` checks native handle and completion
  compatibility. In `vendor/keel/src/protocols/http/http_server.c:258–299`
  listener hooks accept and attach a connection or close its handle.
  Read readiness permits a read. The HTTP connection consumes actual
  bytes through `kl_http_conn_ingest_body`, then dispatches the request.
  The adapter bounds and owns body storage through `ifn_keel_body_data`
  and suspends the connection before handing borrowed spans to the loop
  callback (`src/serving/transports/keel/transport.c:109–250`).
- **Completion.** In Keel's `completion_http_server.c:58–121,1428–1449`,
  `kl_comp_prime_accepts` starts the accept window. `kl_comp_post_recv`
  and `kl_comp_post_send` submit operations. Completion counts drive
  consumption, further sends and `kl_http_conn_send_complete`.
  Close returns the connection through `kl_http_server_conn_release`.
  `kl_http_comp_quiesce_accepts` drains pending accepts on shutdown.
  The same adapter handles protocol dispatch on both paths.
- **Backpressure and close.** `ifn_keel_write` at lines 452–479 maps
  acceptance, limits and closure. A blocked frame registers a writable
  callback and remains owned by the caller for retry. A partially
  accepted failure must not replay a frame. `ifn_keel_complete` waits
  for pending output and the end marker to drain. This establishes local
  completion only. Deadline and abort use asynchronous cancellation.
  `ifn_keel_retired` invalidates the slot before the close callback.
  `ifn_http_closed` handles disconnect while the serving job remains
  subject to independent worker retirement. Keep all transport callbacks
  loop-owned and reject stale generations.

## Backend matrix

| Socket and event selection | Evidence for this review |
| --- | --- |
| Darwin POSIX and kqueue | Default `make -j4 serving-http-check` passed twice around both switches. Includes the fake transport, image tests and 20 startup allocation boundaries. |
| Darwin POSIX and poll | Built and run. Disconnect cases failed. |
| Darwin POSIX and pollcomp | Built and run. Disconnect and teardown failed. Portable completion double only. |
| Linux POSIX and epoll | Default Linux host CI passed on the reviewed PR head with GCC and Clang. Release artifact validation remains separate. |
| Linux POSIX and io_uring | Keel implementation present. No native run in this review. |
| Winsock and select or IOCP | Keel implementations present. Windows host compilation failed in the vision test. No network qualification inferred. |

## Sanitizer cross-check

Darwin arm64 with Homebrew Clang 22.1.8, ASan and UBSan at O1,
using a dedicated pollcomp build directory. The startup allocation
test passed 22 failure boundaries without an owned memory or descriptor
leak. The HTTP suite ran 56 tests and again reported six failures and
ten errors, including the unbind assertion. The captured output had
no ASan or UBSan diagnostic. This does not resolve the lifecycle fault.
A separate Apple Clang O0 startup probe exceeded a 20-second timeout
and provides no additional pass.

## Disposition

Keep cancellation and cleanup checks unconditional where the contract
requires retirement. Resolve the Windows and formal failures first.
Retest the optional backends independently before enabling them.
No adapter, vendor, provider or numerical code was modified by this review.
