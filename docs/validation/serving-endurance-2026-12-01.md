# Cache-enabled serving qualification — 2026-12-01

**Final assessment, 2 December 2026: rehearsal, packaged recovery and eight-hour mixed HTTP/cache qualification passed.**
Inkleberry passed the exercised engine/serving contracts on the pinned RTX configuration: correct execution, resource ownership, cancellation, cache correctness and error reporting.

Tested source: `bbf2a7e36efbcef13d833334e23fc0491712862a`, from a clean,
operator-attested source archive. Runtime C, provider, Keel/pins, kernels,
numerical defaults and goldens are unchanged. Linux RTX PRO 6000 Blackwell Max-Q,
approved GPU UUID ending `0e05`, native epoll, NVFP4 AR, FP8 KV and graphs.
The [JSON receipt](serving-endurance-2026-12-01.json) records exact source,
model/binary/archive identities, workload statistics and operational evidence.

## Acceptance matrix

| Contract | Executed evidence | Status |
| --- | --- | --- |
| Persistent mixed HTTP/SSE | Five cycles, one warmup plus four measured; 65.45 measured seconds | Passed rehearsal |
| Successful responses | 100 graded ordinary responses, three initial jobs | Passed |
| Job accounting and cancellation | 128 jobs, 25 intentional cancellations; five queued cancellations never invoked native work | Passed |
| Cache correctness | Every cycle: cold miss, identical hit, changed-record hit, original-record replay hit; reused 32,768 tokens on hits | Passed |
| Delayed readers and queued work | Two-second application read pause, complete valid SSE/tool output, successful queued request and recovery | Passed |
| Memory and ownership | Peak RSS 1,263.41 MiB; settled RSS 1,262.71–1,263.39 MiB; GPU 17,184 MiB; settled 45 descriptors / eight threads | Passed rehearsal |
| Packaged crash recovery | SIGKILL, new PID, observed HTTP readiness outage, automatic recovery and identical deterministic probe | Passed |
| Activation and rollback | Bad checksum refused without replacing worker; invalid provider rolls back; valid switch, explicit rollback, clean stop/start | Passed |
| Isolation and cleanup | No remaining test app unit; stopped worker; temporary credentials/releases removed; listening ports match pre-drill | Passed |
| Same packaged runtime | HTTP binary/provider hashes are identical to the verified serving archive | Passed |
| Eight-hour stability | 28,806.74 measured seconds, one load; fresh independent wire/lifecycle regrade passed | **Passed (scoped)** |
| Engine/serving acceptance | All exercised correctness, lifecycle, cache and resource checks | Passed |

## Recovery result

All seven packaged recovery events passed. Crash/restart recovered in **53.95 s**,
including the restart delay and model verification/loading. Every recovered process
reported cache policy enabled and returned the same deterministic response hash.
For other events, `recovery_seconds` measures the final readiness poll after a
blocking activation/start command; it is **not** full startup or upgrade duration.

The drill used a unique temporary user-systemd unit/port/private credential and
only corrupted a private copy of the provider. No existing inference service,
host configuration, driver, clock, power limit or GPU-1 workload was changed.
After cleanup GPU 0 returned to 2 MiB and GPU 1 remained at 26 MiB. No real host
reboot or unkillable-driver recovery is claimed. User lingering remains disabled.

## Rehearsal corrections

Three preliminary failures are retained externally and identified by checksum:

1. The delayed-reader test incorrectly required generation to remain active for
   two seconds; the model legitimately completed sooner. It now requires complete
   correct delivery and queued-work progress after the reader pause.
2. Replacing the record inside the saved checkpoint correctly caused a miss.
   Cache-mode calibration now targets 33,024 tokens so the changed suffix follows
   the 32,768-token checkpoint; both reuse and changed answers are required.
3. Comparing shuffled cold-cache and populated-cache endings tripped the RSS gate.
   The same cache-probe sequence now ends every cycle, comparing equivalent
   checkpoint states. The 256 MiB host/64 MiB GPU growth limits are unchanged.

None required a runtime or numerical change. CPU mutation regressions (18 tests),
full host/install/contract checks, lint and extracted reference-free/release checks
passed. CI is reported by the PR, separately from GPU results.

## Final overnight result

The run completed at **2026-12-02 02:58:43 UTC**, with clean exit status 0.
A fresh CPU-only independent regrade reread wire receipts and lifecycle records,
verified source and model/binary hashes, and matched the original final grade.
The original evidence was not modified; temporary recount files were written to
an external assessment directory. No GPU rerun was performed.

| Measure | Observed result |
| --- | --- |
| Measured duration | 28,806.74 s: 8 h 00 min 06.74 s |
| Worker/model loads | 1; no restart hiding a failure |
| Coverage | 1,746 measured cycles × seven actions = 12,222 measured episodes, plus seven warmup episodes |
| HTTP requests | 45,425, including 1,747 intentional overload rejections (429) |
| Admitted jobs | 43,678 admitted and retired; zero remaining active, queued or retained jobs |
| Successful jobs | 34,943, including three initial calibration/baseline jobs |
| Ordinary response checks | 34,940; valid answers/tool arguments, usage, IDs and lifecycle completion |
| Intentional cancellations | 8,735; 1,747 queued cancellations never invoked native work |
| Unexpected failures | No provider/deadline/notification errors, unexpected HTTP errors, output/context-limit failures or dropped observations |
| Prefix probes | 1,747 cold misses and 1,747 each warm, changed-suffix and original-replay hits; correct answers required |
| Settled RSS | 1,262.719–1,263.246 MiB; first-to-last growth **0.527 MiB** |
| Dedicated GPU memory | **17,184 MiB (16.78 GiB)** throughout samples and checkpoints |
| Settled descriptors / threads | 45–46 descriptors / eight threads; final 45 / eight |
| Sampling | 49,913 resource samples; 1,747 equivalent settled checkpoints |

Cancellation coverage includes active/streaming disconnects, a queued request,
and cancellation with prefix reuse. Native phase is not inferred solely from an
HTTP event: these are request-lifecycle checks, not kernel-preemption proof.
Changed-suffix answers and clean ALPHA/BETA probes remained correct after
cancellations. This is one configured credential/trust domain, not a multi-tenant
isolation or simultaneous native-session qualification.

### Latency assessment

Hourly median seconds for like workloads (hours 0–7 are complete windows):

| Hour | Cold prefix request | Warm prefix request | Clean recovery probe |
| --- | ---: | ---: | ---: |
| 0 | 4.058 | 0.460 | 0.0403 |
| 1 | 4.052 | 0.460 | 0.0403 |
| 2 | 4.058 | 0.461 | 0.0402 |
| 3 | 4.266 | 0.612 | 0.0409 |
| 4 | 4.729 | 0.952 | 0.0448 |
| 5 | 4.073 | 0.460 | 0.0403 |
| 6 | 4.056 | 0.460 | 0.0403 |
| 7 | 4.048 | 0.460 | 0.0402 |

There is a real temporary slowdown, not monotonic degradation: hour-four warm
latency is about **2.07×** hour zero and cold latency about **16.5%** higher, then
both return near their initial medians. Across the campaign, median cold/warm
request latency is 4.065/0.461 s. Those are end-to-end workload timings; do not
advertise the ratio as a general inference speedup.

The sampled GPU temperature reached **85.17°C**; settled temperature moved from
51.04°C to 80.08°C. Other-card/shared-host experiments overlapped part of the run.
Clock/throttle-state telemetry and a controlled isolation experiment were not
recorded, so neither thermal throttling nor contention is established as the cause.
The grader enforces correctness/lifecycle/resource bounds; it does not impose a
latency-drift threshold. An isolated thermal/clock characterization would be a
separate performance follow-up, not a reason to repeat this passed lifecycle run.

For this deliberately queued/slow-reader workload, first-output latency is
p50 **97 ms**, p95 **4.05 s**, p99 **4.24 s**. Queue latency is p50 **240 ms**,
p95 **4.04 s**, p99 **4.72 s**. These include intentional interference/queueing and
are not uncongested interactive latency guarantees. Decode-time/token metrics
were unavailable (zero counters), so this run supplies no isolated prefill/decode
tokens-per-second result. Aggregate input counters also include prefix reuse.

### Assessment

**Passed against Inkleberry's engine and serving responsibilities.** The run
validates correct scripted execution, resource ownership, cache answers,
cancellation cleanup, overload rejection and consistent error/job reporting over
eight hours. No progressive resource leakage or stale cached answer was observed.

Model capabilities and autonomous-agent task success belong to the model and
harness. Host provisioning and recovery from machine/driver failure belong to the
operator or supervisor. They are separate integration responsibilities, not
missing acceptance gates for this engine endurance result. Inkleberry remains
responsible for reporting encountered backend errors correctly; numerical fidelity
and regressions introduced by engine changes remain engine responsibilities.

The real long inputs are approximately 33K tokens and 16K tool history. The 65,536
session reservation is capacity, not exercised 65K inference. GB10, Ampere,
speculation and later application builds do not inherit this eight-hour result.
Use the exact measured source/artifact identities when making release decisions.
Historical numerical and model/harness diagnostics remain available separately; their recorded outcomes are preserved.

See [reproduction and contracts](../serving-endurance.md). Raw receipts are outside
Git under `data/ifn-serving-endurance-20261201` on the controller and
`core:/data/scratch/ifn-serving-endurance-20261201`; the final assessment/regrade is
under `final-assessment-20261202`. The tested source remains
`bbf2a7e36efbcef13d833334e23fc0491712862a`; synchronizing the PR with current main
and publishing this report does not relabel the old run as a test of a newer head.
No production service was activated.
