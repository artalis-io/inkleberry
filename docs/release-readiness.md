# Release readiness and qualification matrix

Reviewed 26 December 2026. Match the revision, artifacts, platform,
checkpoint and execution profile to the linked results. A build check
establishes packaging and linkage. Native output, latency and recovery
each require their own measurements.

## Current scope

| Configuration | Evidence and limits |
| --- | --- |
| Mini v0.6.0 | [Release notes](release-notes-v060.md) and [qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.6.0/qualification.json) describe available Linux targets and the exact checks for each archive. The default Linux transport uses Keel 3.6.9 and epoll. |
| Mini v0.5.0 | [Release notes](release-notes-v050.md) and [qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.5.0/qualification.json) cover the Linux packages. The release includes Messages and Chat Completions. The [source tree transport](serving-transport.md) has since advanced to Keel 3.6.9. |
| Mini text | Default latency AR. Use the dated RTX batching and endurance results below for the corresponding profiles. Windows/Ampere remains experimental. |
| Mini images | [Native 4K screenshots](serving-vision.md#native-4k-uhd) on RTX and GB10 use an explicit cell budget. Review [mixed-worker latency](serving-vision.md#keep-interactive-text-responsive) before sharing a worker. |
| Small text | [Isolated dual-GPU pilot](performance/small-decode/small-pilot.md) built from source. Both [gateway runs](performance/small-decode/provider-gateway.md) completed eight hours and missed the 250 ms p95 stream gap objective. Fleet integration remains open. |
| Small images | [Separate singleton build](serving-vision.md#small-singleton-pilot). [S-V8](design/small-vision-retention.md#s-v8-result) demonstrated diagnostic full-window replay. The candidate retention policy failed the decode regression gate. Sustained vision endurance remains open. |

Use the [Mini checklist](mini-release-checklist.md) for a new build.
The older release sections below preserve the scope of their original runs.

## Batched speculation and gateway integration — v0.3.0

[v0.3.0 release notes](release-notes-v030.md) describe this milestone.

| Feature / boundary | Evidence | Disposition |
| --- | --- | --- |
| MTP1 executor/provider/HTTP | [Executor](validation/mtp-executor-2026-12-08.md), [provider](validation/mtp-provider-2026-12-08.md), [serving](validation/mtp-serving-2026-12-08.md) | Source-pinned native RTX results; explicit fixed B2, no refill, slices or prefix reuse. Preserve shared free-form JSON compliance failures. |
| MTP1 eight-hour endurance | [Completed receipt](validation/mtp-fixed-soak-2026-12-08.md) | Scoped pass at runtime base `23eecb5`; later HTTP fixes/gateway mode not retroactively covered. |
| Canonical tokenizer and clients | [Client/gateway receipt](validation/client-gateway-2026-12-08.md) | Native tokenizer/chat/tool parity and direct client results retain the linked pins. |
| Gateway-managed mode | [Isolated qualification](validation/gateway-managed-2026-12-08.md) | 15 actual-HS/extracted-server protocol checks and 14 Linux composition tests passed with a CPU provider double. Native HS deployment remains pending in HS. |
| HTTP failure/flush/tick fixes | PR #120, then green full CI and actual-socket regressions in PR #121 | Later runtime changes; not an extension of the earlier soak. |
| Exact release packages | [v0.3.0 qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.3.0/qualification.json) | v0.3.0 source/build/CI/extracted-package checks; native execution is marked separately. No production service or rollout changes. |

## Mini batching — v0.2.0

The released v0.1.0 single-stream baseline and v0.2.0 batching release are
separate evidence scopes. Exact released archive/load/recovery acceptance is in the
[release qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json).
See the [release checklist](mini-release-checklist.md) and [v0.2.0 notes](release-notes-mini.md).

| Feature / boundary | Executed evidence | Candidate disposition |
| --- | --- | --- |
| Native grouped MMA, private histories and grouped experts | [Long outputs](validation/mma-long-output-2026-12-03.md), [expert grouping](validation/grouped-moe-2026-12-03.md), [graphs](validation/cohort-graphs-2026-12-03.md) | Scoped RTX numerical/task and lifecycle evidence; preserve the distinct legacy profile. Native width experiments do not establish HTTP widths. |
| Public provider cohorts and independent retirement | [Batch provider](validation/provider-batch-2026-12-05.md), [incremental lifecycle](validation/provider-lifecycle-2026-12-05.md) | Additive ABI, B=2 serving contract; not multiple GPU execution owners. |
| HTTP throughput, cancellation and output isolation | [Fixed cohorts](validation/fixed-cohort-http-2026-12-05.md), [independent completion](validation/http-independent-completion-2026-12-05.md) | Opt-in greedy grouped MMA; retain the recorded strict JSON baseline failure. |
| FIFO lane refill and bounded prompt admission | [HTTP refill](validation/http-lane-refill-2026-12-05.md), [HTTP prefill](validation/http-prefill-2026-12-06.md) | Refill is opt-in. Slices default on only with throughput/refill; <=2048 tokens per operation is not a wall-clock bound. |
| Composed shutdown and stale-generation protocols | [Continuous lifecycle](formal-continuous-lifecycle.md) | Bounded source-pinned protocol evidence complements runtime tests; no CUDA arithmetic proof. |
| Corrected mixed-cohort eight-hour endurance | Two historical failures; corrected runtime merge `bbc84e8b659a8cee31d60fb33ff205cc5737a681`, qualifier `4eb55bfff716bed7c874f14de6a8af52dd7f5199` | **Passed (scoped):** corrected run completed 28,880.814 s with 7,146 admitted/retired, 340 correctly classified deadlines and zero drops. [Receipt](validation/cohort-endurance-2026-12-07.md). Both prior failures remain preserved. [Timeline and remaining gates](mini-release-checklist.md#endurance-and-revision-reconciliation); do not substitute historical singleton endurance. |
| Fixed-cohort MTP1 eight-hour HTTP | Harness `d0450c943480bb86242e01e085c2e0c0ef7f571e`, runtime base `23eecb546a0ae92c0f834abe8b33be0f53e1e98d` | **Passed (scoped):** 28,845.527 measured seconds, 11,007 admitted/retired, 579 active cancellations, 579 deadlines and zero drops. Fresh independent regrade and vLLM restoration passed. [Receipt](validation/mtp-fixed-soak-2026-12-08.md). Fixed B2 only; later PR #120 fixes are not retroactively covered. |
| Subsequent request capability and completion-ID fixes | [C audit and resolution](audits/2026-12-06-c-audit.md), merged [PR #108](https://github.com/artalis-io/inkleberry/pull/108), merge `ca7e4610c33a9b9ff016af53744d84d846de457e` | Host/HTTP regressions and CI are separate evidence; original soak predates these fixes, the corrected rerun includes them. |
| Logger and transport timer fixes | [Logger protocol](formal-logger.md), [timer ordering](deadline-timer-ordering.md), [executed timing checks](validation/deadline-timer-ordering-2026-12-07.json) | CPU/socket, ASan/UBSan, TSan and scoped TLA+/Lean passes; corrected integrated endurance also passed for the linked source/configuration. |
| Released artifact and capacity envelope | [Release qualification](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json) | Use the exact artifact hashes, measured workload/configuration and scoped recovery results in the release record. CPU CI and older results do not extend this envelope. |

## Status meanings

| Status | Meaning |
| --- | --- |
| Build-tested | Compilation/link/install/ABI checks ran; no model quality follows. |
| Runtime-tested | Real model execution completed for the linked configuration. |
| Passed (scoped) | All required checks in that particular suite passed. |
| Failed / mixed | Execution may complete, but at least one required acceptance check fails. |
| Pending | No passing completed receipt; running jobs are pending too. |
| Experimental | Explicit opt-in; additional platform/numerical limits remain. |

## Device and profile coverage

All rows concern Inkling-2-Mini. Model weights remain external. Profiles called
`fixed` have different draft counts in historical experiments: seven in the
original golden sweep, four in later serving runs. Use receipt settings rather
than treating a profile name as a complete reproducibility contract.

| Platform / profile | Build and native execution | HTTP / lifecycle evidence | Boundary |
| --- | --- | --- | --- |
| Linux AMD64, RTX PRO 6000 Blackwell Max-Q, `sm_120a`, NVFP4 AR | Runtime-tested; engine/provider parity and deterministic repetitions | Scoped passes: text/context, tools, mixed traffic, prefix caching | Preferred controlled target; pinned eight-hour HTTP/cache qualification passed. [Receipt](validation/serving-endurance-2026-12-01.md). |
| Same RTX, fixed/adaptive MTP | Runtime-tested | Scoped persistent, mixed, 8K/16K/32K tool and Pi history passes | Speculation is workload-dependent; no universal speedup or distribution-equivalence claim. |
| Linux ARM64, DGX Spark GB10, `sm_121a`, NVFP4 AR | Runtime-tested; engine/provider agree on all original cases | Scoped tools, two mixed seeds and Pi history passes | Unified-memory telemetry; numerical differences remain. No equivalent eight-hour HTTP/cache/service-recovery qualification. |
| Same GB10, fixed/adaptive MTP | Runtime-tested | Scoped persistent, mixed, long-tool and Pi history passes | Device/profile-specific quality and timings; do not inherit RTX qualification. |
| Windows x64, RTX 3090 Ti, `sm_86`, NVFP4 | Runtime-tested with experimental opt-in; MSVC/clang-cl C builds | POSIX HTTP server not qualified on Windows | Keep experimental; NVCC used MSVC as its CUDA host compiler in both C toolchains. |
| Linux `sm_86` configuration | Build/policy checks exist | No Linux/Ampere HTTP qualification indexed here | Windows hardware results do not qualify Linux serving. |
| RTX, FP8-dense or BF16-dense (`exact`), AR | Real native precision study | These profiles not qualified through the HTTP production composition | `exact` retains mixed experts; it is not an all-BF16 or mathematically exact model. |
| Native sampled decoding | Original native/ABI and semantic smoke evidence | No separate broad sampled-HTTP qualification | Native seeded sampling passes do not prove speculative distribution preservation. |
| macOS ARM64 | CPU host/library/build consumers | No native GPU backend qualified | Host portability is separate from CUDA inference. |

Sources: [original RTX/GB10 sweep](validation/blackwell-gb10-2026-11-26.md),
[Windows/Ampere](validation/ampere-windows-2026-11-27.md),
[GB10 AR serving](validation/gb10-serving-2026-11-30.md),
[speculative serving](validation/speculative-serving-2026-11-30.md),
[precision trade-off](validation/rtx-precision-tradeoff-2026-12-01.md),
[build contracts](build.md), [experimental Ampere](experimental-ampere.md).

## Context and execution contracts

| Contract | Recorded evidence | What it does not establish |
| --- | --- | --- |
| Real RTX text prefills | 517, 2,041, 8,191, 16,387 and 32,761 input tokens; 15 retrieval checks per size | Arbitrary task quality at those lengths. [Receipt](validation/serving-context-2026-11-30.md) |
| Tool history | Real approximately 8K/16K/32K inputs on RTX and GB10; AR/fixed/adaptive | All tool schemas, unbounded histories or contexts above those tested. [Receipt](validation/speculative-serving-2026-11-30.md) |
| Context admission | 65,536-token session reservations and over-limit rejection tested on RTX | Actual 65K prefill or 65K completion. Capacity is not exercised context length. [Receipt](validation/serving-context-2026-11-30.md) |
| 64K+, 128K, 1M real prompts | No passing completed qualification indexed here | Do not advertise from a model setting, successful allocation or build. |
| Native cache lifetime | RTX installed-ABI overnight run: 190,835 stress requests; scope switches and cancellations | Multiple native sessions or all devices/profiles. Separate pinned eight-hour HTTP/cache run passed below. [Receipt](validation/worker-lifetime-2026-11-28.json) |
| HTTP prefix reuse | RTX AR: 72 baseline-matching tasks, 12 cancellation recoveries, real long-prefix hits | Multi-credential native HTTP or distributed cache. Separate eight-hour single-trust-domain run passed below. [Receipt](validation/http-prefix-cache-2026-12-01.md) |
| Partial-prefill cancellation | RTX AR/fixed/adaptive: 3/3 per profile, verified partial progress and exact recovery | Kernel preemption, device-loss recovery or corresponding GB10/Ampere result. [Receipt](validation/prefill-cancellation-2026-11-30.md) |
| Concurrent HTTP clients (historical singleton) | Bounded FIFO queue, saturation, disconnect and recovery checks | Does not qualify later B=2 refill or tenant fairness. [Receipt](validation/mixed-http-2026-11-30.md) |

## Numerical regression evidence and model/harness diagnostics

Numerical fidelity and engine-induced regressions are engine concerns. Model and
harness task scores are diagnostic evidence, not blanket engine release blockers.
These cohorts differ. Their scores must not be added, compared as one benchmark,
or silently replaced with a later, easier suite. Once outputs are inspected, a
frozen cohort is regression evidence rather than a fresh held-out claim.

| Gate | Recorded result | Release implication / follow-up |
| --- | --- | --- |
| Seven semantic smoke tasks, four profiles | 28/28 on each of RTX, GB10 and Windows/Ampere | Useful narrow acceptance; not general quality equivalence. [Receipt](validation/semantic-acceptance-2026-11-27.md) |
| Frozen 100-task RTX assessment, adaptive | **81/100; arithmetic 1/20**, other four families 20/20 each | Failed all-task gate; disclose poor arithmetic. [Repository-only assessment](https://github.com/artalis-io/inkleberry/blob/main/eval/records/rtx-assessment-2026-11-28.json) |
| Arithmetic diagnosis | Same one pass / 19 failures in original production, production AR, source-BF16 AR and independent BF16 reference | Supports a model/task failure for this cohort, not universal engine correctness. [Repository-only diagnosis](https://github.com/artalis-io/inkleberry/blob/main/eval/records/arithmetic-diagnostic-2026-11-28.json) |
| Twelve-task RTX precision cohort | NVFP4 10/12, FP8-dense 10/12, BF16-dense 11/12 | Prose bounds fail; retain NVFP4 default on this evidence. [Receipt](validation/rtx-precision-tradeoff-2026-12-01.md) |
| Same frozen tasks through HTTP/SSE | 144 task responses match native content/usage; quality remains 10/12 | Handler parity passes; native quality failures remain. [Receipt](validation/heldout-http-2026-12-01.md) |
| Longer output phase cohort | Full matrix fails: long C tasks and some prose unqualified | No broad sustained coding/prose throughput claim from copy rates. [Receipt](validation/sustained-phases-2026-12-01.md) |
| Frozen 8K native/HF differences | HF succeeds on C/prose where default native fails; BF16-dense control recovers exact HF C tokens | Weight/execution-profile sensitivity established; kernel/packing cause unproven. [Reference](validation/phase-hf-reference-2026-12-01.md), [controls](validation/rtx-precision-controls-2026-12-01.md), [operator analysis](validation/rtx-projection-reference-2026-12-01.md) |
| Original cross-device goldens | RTX 28/28, GB10 17/28, Ampere 11/28 | Do not refresh goldens or equate divergence with garbage. Distribution/quality equivalence is unproven. [RTX/GB10](validation/blackwell-gb10-2026-11-26.md), [Ampere](validation/ampere-windows-2026-11-27.md), [logits](validation/gb10-boundary-logits-2026-11-28.md) |
| Pi multi-turn reliability | Original preserve-policy suite **2/4** | Model/harness workflow outcome, tracked separately from engine acceptance. [Receipt](validation/pi-reliability-2026-11-30.md) |
| Pi explicit interrupted-turn abandonment | Cancellation case passes twice; full alternative-policy runs **3/4**, with different remaining failures | Client-policy improvement, not replacement of the 2/4 score or general read-loop fix. [Receipt](validation/pi-cancel-resume-2026-11-30.md) |

## Operational release gates

| Gate | Current evidence / requirement |
| --- | --- |
| Host protocol verification | Sixteen foundational source-pinned TLA+/Lean scopes, subsequent cohort/refill/prefill extensions and a separate diagnostics logger scope, with actual-C regressions and negative variants. Bounds and assumptions remain explicit; this is separate from native GPU qualification. [Coverage](formal-verification.md); [closeout](formal-closeout.md) and [resolved maintenance](formal-maintenance.md). |
| Source/artifact identity | Allowlisted, checksummed, extracted packages and installed consumers exist; manifests are not signatures. Match exact candidate/model/toolchain identity. [Contract](releases.md) |
| Package recovery | RTX cache-enabled packaged SIGKILL/restart, readiness outage, activation and rollback passed (53.95 s crash recovery). [Receipt](validation/serving-endurance-2026-12-01.md) |
| Single-stream RTX release candidate | Installed package at `6c49a8149499`, mixed HTTP/cache, long tools, persistent HTTP, native ABI/goldens and cross-revision recovery. [Candidate evidence](validation/rtx-release-candidate-2026-12-02.md); exact artifact/tool identities and scope recorded there. |
| Eight-hour mixed HTTP/cache test | **Passed (scoped):** 28,806.74 s, 34,940 ordinary checks, 8,735 intentional cancellations; fresh independent regrade passed. RSS growth 0.527 MiB; GPU memory flat. Temporary latency drift recovered; pinned source only. [Receipt](validation/serving-endurance-2026-12-01.md) |
| Boot operation | Host user manager/lingering is an external prerequisite; a service restart drill is not a host reboot test. [Contract](serving-package.md) |
| Public access | Current transport binds loopback; deploy external TLS/access policy separately. One configured key is one trust domain, not tenant administration. [Contract](http-prefix-cache.md) |
| Release decision | Record required device/profile/workload gates, review open failures, and attach exact passing receipts. No numerical readiness score or green CI badge replaces that decision. |

## External integration responsibilities

The operator/supervisor owns host provisioning, reboot recovery and GPU/driver
recovery. The model and harness own task capability and agent behavior. These are
not engine endurance acceptance gates. Inkleberry owns correct error reporting
and resource disposition at its API boundary. The packaged process recovery drill
is integration evidence; the recorded run does not exercise host or GPU reset.

## Updating this index

Add evidence under the existing [documentation structure](project-structure.md).
Keep older failures and source identities intact; link a later resolution and its
actual policy/profile instead of overwriting history. A newly merged feature does
not inherit every older hardware result automatically. Update running gates only
after their final independent grader passes, and distinguish pending work from
failures that reproduce in a trusted reference.

The [CPU quantization audit](validation/rtx-quantization-diagnosis-2026-12-01.md)
checks all first-projection weights against original BF16: zero scale/code policy
mismatches, with 9.49% relative L2 represented-weight error. This supports the
existing first-operator attribution to weight precision; it does not resolve
whole-model 8K quality or change the default precision policy.

The [second-RTX intervention](validation/rtx-second-gpu-projection-2026-12-02.md)
recovered all 625 HF code tokens and passed the prose checks by replacing only
first-layer Q/R/G/S outputs with original-BF16 weights. Its NVFP4 replay control
still fails both tasks. This is two-task diagnostic evidence, not held-out or
production qualification; defaults and kernels remain unchanged.
