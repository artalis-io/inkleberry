# Inference and serving axis audit

23 December 2026. Clean C16 baseline `f10453fbbb994de1fd6cd7efb64d66f8ad8eb8a2`
and a separate transport update. Applied the Jev Bush axis checklist at
`8a07493d990a49669a70348a074da99648ab778d` to Inkleberry's own contracts.
The [architecture assessment](2026-12-23-architecture.md) covers component
responsibilities and sequencing. The [C audit](2026-12-23-c-audit.md)
covers ownership, parsing, arithmetic and execution.

## Findings

| ID and impact | Evidence and concrete scenario | Smallest follow-up |
| --- | --- | --- |
| AX1 medium, build identity | `Makefile:72–75,740–741` omits Keel BACKEND from the configuration stamp. On both pins, after building pollcomp, requesting poll for the same archive with otherwise identical flags returned success, left the digest unchanged and retained `event_pollcomp.o` and `event_pollcomp_builtin.o`. The inner forced Make runs only when the outer target fires. | Use distinct build directories now. Track effective backend in a Keel-specific prerequisite, recreate the archive on change and test both directions. Check archive membership, since updating an archive can retain old members. |
| AX2 high for completion adoption | `test/serving_http.py` failed with identical test names on both Keel versions. Disconnect while unwinding produced 504 instead of 200, poison handling saw 504 instead of 503, and FIN behind unread bytes missed cancellation. Allocation-fault teardown also failed, see C1. | Keep Darwin on kqueue and Linux on epoll. Separate hangup-capability expectations from unconditional cleanup guarantees. Investigate teardown independently. Require clean retirement on both loops before expanding support. |
| AX3 medium for model portability | `src/serving/http/server.c:1100–1104` rejects top-k above 200058 before admission. `src/infer/infer_request.c:49,436` uses that same limit on the regular path. A hypothetical larger vocabulary could support 200059 while HTTP rejects it. Reasoned from guards. | Separate representability from model policy. Preserve the current model limits with direct and HTTP boundary tests. |
| AX4 medium for reuse | `src/infer/infer_request.c:5–12,133–138` recognizes two MMA profiles in common code. `mk/qualification.mk:658–660` links vision code and the host archive into conformance. The synthetic adapter alone demonstrates a narrower include boundary. | Move profile decoding behind provider-specific admission. Add a minimal link target after stateful conformance. Archive presence alone does not establish that every object is linked. |

## Traces and contract

1. **Readiness.** The upstream Makefile selects kqueue here and epoll on
   Linux by default. Keel drives connections and calls `ifn_keel_body_create`
   and `ifn_keel_body_data` for bounded input. `ifn_keel_request` assigns a
   response generation, installs async callbacks and suspends the connection
   before handing borrowed spans to `ifn_http_request`. `ifn_http_parse`
   creates owned input. `ifn_serving_submit` transfers it on success. A
   rejected submission releases the owner locally and selects 429 for
   principal saturation, 504 for expiry or 503 for unavailable capacity.
2. **Completion.** Building Keel with BACKEND=pollcomp selects the portable
   completion driver. Accept, receive, send and retirement remain inside
   Keel's `completion_http_server.c`. The same adapter callback table runs.
   The hangup contract in `vendor/keel/include/keel/http_server.h:76–84`
   specifies best-effort peeking on non-Linux pollcomp. A FIN behind unread
   input can go unseen. This explains a capability mismatch, leaving the
   allocation-fault assertion open.
3. **Dispatch and output.** `ifn_serve_worker` owns the provider and calls
   `ifn_serving_worker_step`. Singleton create/run uses the negotiated table.
   Fixed cohort, refill and slices require their own negotiated methods.
   `ifn_serving_emit` copies into a bounded per-job ring. `ifn_http_pump`
   frames JSON or SSE. `ifn_keel_write` uses atomic stream admission. BLOCKED
   retains a single frame and arms a writable callback. A permanent failure
   goes through `ifn_http_fail` without replay. `ifn_http_stalled` arms on
   waiting and refreshes on increasing transport progress. The adapter
   subtracts pending bytes from accepted wire bytes. This measures handoff
   to the socket layer, with no peer-delivery guarantee.
4. **Finish and stop.** `ifn_keel_complete` drains, ends once and completes
   after pending bytes clear. `ifn_keel_cancel` recognizes a drained end.
   `ifn_http_closed` handles disconnect, while the core protects published
   handles during `ifn_serving_cancel`. Slot generations reject stale events.
   Worker completion precedes `ifn_serving_retire`. The adapter deadline
   adds a checked millisecond tick after sampling request start. Loop-only
   callbacks and a thread-safe wake keep network ownership separate.
   `ifn_serve_signals` calls `ifn_http_stop`. The first stop closes admission,
   the next stop or drain timeout cancels remaining jobs. An unusable session
   ends service for process replacement. Worker join, adapter teardown and
   logging have distinct lifetimes.
5. **Selection and numerics.** `ifn_serve_profile_find` selects once at
   startup. Both current models select the Inkling codec. Mini reports
   resolved device, weight and execution profiles in model/session info.
   `ifn_cpu_profile_find` rejects unavailable tiers. CPU and native Mini
   share `ifn_mini_visit_at`. CUDA scope and completion hooks live in
   `device_cuda.c`, while `engine_forward_phases.h` still binds concrete
   kernels and shapes. Small selects its own two-device plan and pinned
   profile. A second worker requires a new ownership contract. Another
   device needs executable operators in addition to resource callbacks.
6. **Protocol scope.** OpenAI and Messages parsing and tool rendering feed
   the same admission path. There is no Jev Bush MCP client in this product.
   A second transport must implement generation, wake, atomic write,
   progress and exactly-once close. Multiplexed HTTP would need explicit
   stream-level limits and cancellation tests.

## Compatibility and proof limits

| Combination | Evidence on this revision |
| --- | --- |
| Darwin arm64 kqueue × HTTP/1.1 × ABI doubles | Default host suite passed. Verified `event_kqueue.o` in the archive. |
| Darwin arm64 pollcomp × HTTP/1.1 × ABI doubles | Built in an isolated tree with Clang ASan/UBSan. Partial pass, AX2 blocks qualification. |
| Linux epoll and Linux pollcomp | Epoll passed the default, installed and sanitizer socket suites. Pollcomp failed the same allocation-fault tests on both releases. |
| io_uring, Windows IOCP, TLS, HTTP/2 | Outside this release's tested serving surface. Windows host library checks do not qualify POSIX serving. |
| CPU scalar and arm64 SIMD × FP32 reference | CPU operator, SIMD and ABI tests in host check. AVX2 and real-model parity unmeasured here. |
| Mini CUDA eager, graph, adaptive, batched and vision | Host contracts and doubles only in this review. No equivalence assumption across weight or KV formats. |
| Small accelerated pilot × two GPUs | CPU admission and cohort tests only for native planning. Independent arithmetic and FP64 gates still apply. |

Boundary checks and direct searches found no concrete Keel objects in core
or HTTP, and no yyjson or CUDA implementation dependency in core. Source
mappings constrain the checked transitions for admission, shutdown, deadlines,
rings, preparation and retirement. They do not prove external event ordering,
allocator callbacks, model quality or GPU behavior. No fresh exhaustive formal
verification campaign was run.

## Keel update

GitHub release metadata excludes 4.0.0-rc.1 and rc.2. The latest published
stable [v3.6.9](https://github.com/artalis-io/keel/releases/tag/v3.6.9)
peels to `f3dc96c5f37b6d4151e4b79368e0dd5ee95adf9b`. Compared all 428
baseline files with v3.6.4 and imported the same upstream subset plus
`tests/protocols/http/test_http_file_tail.c` required by the test inventory.
The 429 files match upstream. Public header changes reviewed across these
tags were documentation and version updates. Upstream changes include HTTP
framing, response handling and socket behavior. MIT and llhttp pins remain
unchanged. Updated compile-time, runtime and reported versions, inventories,
dependency test, current documentation and the three affected source maps.
No inference, HTTP policy, deadline or retirement transition was edited.

## Execution ledger

* Darwin arm64, Homebrew Clang 22.1.8 and clang-format 18. Passed
  `make lint audit-check generated-check`,
  `make -j4 check install-check install-contract-check` and
  `make reference-free-check`. This includes serving boundaries and the
  synthetic executor.
* Matched pollcomp control and candidate with Clang, -O1, frame pointers,
  ASan/UBSan and no sanitizer recovery. Each `test/serving_http.py` run
  reported 55 tests, six failures and ten errors including subtests and
  teardown. Compared the failure and error names directly. No sanitizer
  diagnostic in that output. Separately ran image, HTTP qualification,
  batch and refill scripts and fake and OOM binaries successfully on 3.6.9.
* Local Small preflight build, admission, cohort and recovery checks passed.
  The three protocol configurations passed locally under Clang ASan/UBSan
  with Darwin dead stripping in place of GNU section GC and without the
  Linux leak option. The repository script was unchanged. HTTP evidence
  tests ran 12 with one Linux procfs skip on macOS. Windows, model-backed
  CUDA, throughput and quality qualification remain separate.
* Passed `make release-check` including an isolated rerun with the three
  reports on the source allowlist. Passed `make -j4 sanitize`, both fuzz
  smoke targets, `serving-sanitize`, `serving-http-sanitize`,
  `serving-thread-sanitize` and `serving-http-thread-sanitize` on macOS.
* Linux x86-64 control on rtx-85b4, GCC 13.3, isolated C16 archives,
  ASan/UBSan and GPUs hidden. Verified backend objects in each archive.
  Epoll passed all 55 HTTP tests. Pollcomp reported two failures and ten
  errors limited to the two allocation-fault tests, including the same
  worker-unbind assertion at line 603. The Darwin cancellation timing
  failures did not occur on Linux.
* Linux x86-64 candidate `d9f097f` on the same host and flags. Epoll
  passed all 55 HTTP tests with GCC ASan/UBSan and both normal and installed
  hosts. Serving core, HTTP, installation and architecture conformance passed.
  Pollcomp produced the same two failures, ten errors and unbind assertion.
  The ordered failure and error names matched the control. This comparison
  narrows the observed difference to the tested backend configurations.
* Small preflight, admission, cohort and all three protocol configurations
  passed with both GCC 13.3 and Clang 18.1.3 on Linux. Recovery and all 12
  HTTP evidence tests passed. These use CPU doubles without model weights.
