# Cache-enabled serving qualification — 2026-12-01

**Status: short rehearsal and packaged recovery passed; eight-hour run is running.**
Do not treat this report as a passed overnight qualification or production certification.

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
| Eight-hour stability | One guarded worker under the bounded temporary unit below | **Running** |
| General model quality and cross-device numerical accuracy | Existing separate reports retain their known limitations | Not requalified here |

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

## Overnight run

The eight-hour measured run is active under `ifn-http-endurance-20261201.service`,
with owned tmux controller `ifn-endurance-20261201`. The temporary unit has a hard
8 h 32 min lifetime and process-group cleanup; it is not enabled at boot and does
not replace an existing service. An independent controller keeps the command alive
across SSH disconnects while the existing user manager is available. The runner
stops on ordinary failures, foreign GPU work or resource growth; it never restarts
the worker to hide a failure. Model/session load happens once.

```sh
ssh core 'cat /data/scratch/ifn-serving-endurance-20261201/overnight/progress.json'
ssh core 'systemctl --user status ifn-http-endurance-20261201.service --no-pager'
# Available only after termination and final receipt validation:
ssh core 'cat /data/scratch/ifn-serving-endurance-20261201/overnight/summary.json'
```

A successful final result must include `passed: true`, at least 28,800 measured
seconds, all seeded cycles, cache/answer/cancellation/accounting checks, clean
shutdown, unchanged source/artifacts and resource limits. A running process or
partial progress file is insufficient. Hourly like-workload latency distributions
support drift review. HTTP wall latency is not isolated decode throughput.

See [reproduction and contracts](../serving-endurance.md). Raw receipts are outside
Git under `data/ifn-serving-endurance-20261201` on the controller and
`core:/data/scratch/ifn-serving-endurance-20261201`. The source measured here predates
this documentation-only evidence commit. No production service was activated.
