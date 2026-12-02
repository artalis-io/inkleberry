# RTX single-stream release candidate — 2 December 2026

**Passed. The single-user, single-active-generation RTX runtime/serving milestone
is complete for this source-pinned configuration.** Batch decode can proceed as a
separate design and implementation milestone, preserving this regression baseline.

The candidate is built from `6c49a8149499cd240de363b5b83cdb137ebdde8b`, version
`0.2.0-dev`, with unmodified runtime, kernels, numerical defaults and goldens.
It is an immutable candidate artifact, not a new stable-version tag.
[Machine-readable evidence](rtx-release-candidate-2026-12-02.json) binds the
artifact, source inventory, assets, environment, commands, receipts and results.

## Artifact and configuration

| Item | Identity |
| --- | --- |
| Archive | `inkleberry-runtime-0.2.0-dev-linux-x86_64-cuda-sm120a-serving-6c49a8149499.tar.gz` |
| Archive SHA-256 | `16a5427c1092f349c069ce5f292f1a1e3fee5978278ce9237b4df66133ae8a8e` |
| SHA256SUMS digest | `bddc13dc11ae0566d5f91572c5d96b273fee68238a5c0d8d23be92ab39122001` |
| Device | RTX PRO 6000 Blackwell Max-Q, GPU 0 on `core` |
| Build | Linux AMD64, CUDA 13.5.37, `sm_120a`, driver 620.70.10 |
| Serving | Keel 3.6.0, epoll, loopback HTTP/SSE, bounded single native slot |
| Default execution | Inkling-2-Mini NVFP4 AR, FP8 KV, CUDA graphs |
| Assets | Frozen tokenizer, main and MTP hashes in the JSON record; kept external |

The verified archive is retained on the controller at:

```text
/Users/mark/artalis.io/data/ifn-rtx-release-candidate-2026-12-02/
```

The isolated build, installed artifact and raw qualification evidence remain at:

```text
core:/data/scratch/ifn-rtx-release-candidate-20261202-6c49a81/
```

Archive verification succeeded before extraction. Repackaging identical built
inputs produced the same archive digest. This establishes deterministic packaging,
not bit-identical independent CUDA compiler builds. HTTP launch copies match the
installed server/provider byte-for-byte; the persistent HTTP run uses the installed
paths directly. Native engine libraries match those in the packaged SDK.

## Executed acceptance

| Gate | Result |
| --- | --- |
| Mixed HTTP/SSE, cache and metrics | One model load; six cycles including warmup; 42 episodes; 120 independently graded ordinary responses. All 153 admitted jobs retired: 123 successful including initialization, 30 intentional cancellations. |
| Prefix reuse and recovery | Cold miss, identical hit, changed-suffix hit and original replay; correct answers and counters; six queued cancellations never invoked native work. |
| Bounded serving | Queue saturation, deliberate 429, slow reader, active/stream/queued cancellation, deterministic recovery; zero unexpected provider, notification, deadline or output-limit failures. |
| Long tool conversations | Six cases: collected/SSE at approximately 8K, 16K and 32K real prompt tokens; 24 correlated tool/result/final-answer turns with independently counted usage. |
| Persistent HTTP | 128 measured actions, eight action families × 16; 972 HTTP operations including probes/metrics. One loaded worker; all 291 admitted jobs retired. Deliberate auth/context failures remained isolated. |
| Installed public ABI | Compiled against packaged headers and shared provider; real generation, copied inputs, cache isolation/reuse, BUSY, cancellation and recovery passed. |
| Installed provider goldens | All 28 workload/profile groups matched frozen tokens; one warmup plus five measured repetitions per group. |
| Direct-engine goldens | All 28 groups matched independently with the same repetition policy. |
| Independent regrade | Fresh copy of mixed wire/lifecycle receipts reproduced the full original grade; updated service validator accepted the cross-revision report. |
| Package recovery | All eight required events passed; exact release executable verified at each readiness checkpoint. |
| Isolation and cleanup | Temporary unit, credentials, configuration and release copies removed. Existing listening ports and Inkleberry unit inventory unchanged; GPU 0 returned to 2 MiB, GPU 1 remained at 26 MiB. |

The golden matrix includes AR, fixed/adaptive speculation and seeded sampling.
The HTTP candidate gate uses AR; this does not promote speculative decoding to the
default or change existing numerical policy.

Mixed-workload settled RSS rose from **1,262.75 to 1,263.41 MiB** (0.66 MiB).
Dedicated GPU memory stayed at **17,184 MiB / 16.78 GiB**; descriptor/thread counts
stayed at **45 / 8**. The five measured cycles lasted 82.87 seconds, excluding
warmup and setup. These are bounded-run observations, not a new endurance claim.
HTTP decode timing was unavailable for this profile; no throughput was inferred
from wall-clock HTTP latency. Existing phase benchmarks remain separately indexed.

## Actual upgrade and recovery

The previous package was the independently verified eight-hour candidate at
`bbf2a7e36efbcef13d833334e23fc0491712862a`. Its archive digest was
`290a2a1bc1f48e2aa4fb81eb81b3032711306b25dd23d3d776fecf8900820b78`.
Both original releases remained unchanged; only a private broken-provider copy
was corrupted for failure injection.

The isolated drill passed, in order:

1. Start the previous release and verify the deterministic probe.
2. Kill/restart it, observing an HTTP readiness outage and a new PID.
3. Reject an incorrect candidate checksum without replacing the worker.
4. Attempt an invalid-provider candidate and automatically restore the previous release.
5. Activate the real new candidate and verify its executable and response.
6. Kill/restart the new candidate; observe outage, new PID, cache policy and the same response.
7. Roll back to the previous artifact and verify its executable and response.
8. Clean stop/start and complete removal of the temporary instance.

New-candidate crash recovery took **54.44 seconds**, including restart delay,
artifact verification and model preparation. The earlier package recovered in
54.95 seconds. Other `recovery_seconds` fields time a final poll after blocking
activation, not the whole upgrade duration. The complete drill took 358.30 seconds.

The recovery controller was reviewed at `b53f8e6`; its exact file hash and the
later receipt-grader hash are recorded separately from the runtime source.
The added previous-release options and release-selection regression checks affect
qualification tooling only. The original source-archive controllers are retained
for HTTP/native checks. No Keel, runtime, ABI, CUDA or golden changes were made.

## Reproduction and retained attempts

Build used the existing `BACKEND=epoll make -j8 CUDA_ARCH=120a serving-package
.build/context-tokens`, with the exact source revision and external captured
source manifest. The [candidate guide](../release-candidates.md) contains runnable
qualification commands. `campaign.json`, `service-command.json`,
`native-campaign.json`, `build.log` and the hashed raw receipts preserve the exact
executed commands and environment identities.

One additional diagnostic benchmark compile initially omitted its private
`host_clock.h` harness include path. The corrected invocation adds its clock/hash
headers while linking inference against the installed provider; no product fix
or fixture change was needed. Both attempt logs are retained. The public-ABI
lifecycle client compiled on its first attempt.

Final evidence collection found that the original long-tool controller retained
its stopped-instance test key. It was removed explicitly. The first local evidence
archive was discarded; final collection excludes key files. The maintained runner
now removes its key in `finally`, including pre-spawn manifest-write and process
startup failures, with real-filesystem CPU regressions for both paths and preservation of pre-existing
credentials. Launch failures remove only keys created by that launch. No production
credential was involved, and no credentials are included in the final retained
archive. This tooling fix changes no installed runtime bytes or GPU results.

## Milestone boundary

This closes single-user, single-active-generation engine/serving development for
the recorded RTX profile. Continue maintenance, security, regression tests and
source-mapped lifecycle verification. Keep the existing known model/task and
cross-device diagnostics in [release readiness](../release-readiness.md).

The prior eight-hour receipt remains historical evidence at its own source; no new
eight-hour campaign is claimed. GB10/Windows were not requalified here. Host reboot
and driver reset were not tested. User lingering is disabled on this host, so boot
autostart needs an operator-managed prerequisite. No host configuration or existing
inference service was changed. Batch decode and multi-user identity are outside
this single-stream milestone.
