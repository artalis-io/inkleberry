# Mini batching release candidate checklist

Reviewed 7 December 2026 against main merge
`bbc84e8b659a8cee31d60fb33ff205cc5737a681`. This is release preparation, not
release approval. `VERSION` is 0.2.0; publication/tagging requires final candidate
acceptance. No deployment is created by this checklist. [Evidence index](release-readiness.md) distinguishes
recorded passes, failures and pending gates.

## Supported configuration contracts

The production entry point is `apps/serve/`; the existing
[service configuration template](../deploy/service.env.example) and
[packaged operation guide](serving-package.md) remain authoritative.

| Setting | Default / compatibility rule |
| --- | --- |
| Policy | `INKLEBERRY_SERVE_POLICY=latency`: legacy singleton, one GPU owner. |
| Decode | `ar`; `fixed`/`adaptive` are explicit singleton choices requiring verified MTP assets. |
| Throughput | Explicit `POLICY=throughput`, `PROFILE=ar`, greedy sampling, prefix reuse disabled; B=2 `grouped-mma-v1`. Missing required provider tables fail closed. |
| Cohort wait | `INKLEBERRY_SERVE_COHORT_WAIT_MS=2`, configurable 1..100 ms; no wait added to latency policy. |
| Refill | Off when omitted; `INKLEBERRY_SERVE_REFILL=1` opts in and requires throughput. Explicit `=0` is rejected by the current numeric parser. |
| Prompt slices | Default on only with throughput/refill; `INKLEBERRY_SERVE_PREFILL_SLICES=0` explicitly selects synchronous admission. Bounded operation size is not a real-time guarantee. |
| Prefix reuse | Off by default; authenticated principal supplies cache scope. One shared key remains one trust domain. |
| Access | Loopback listener; unauthenticated health only, configured authorization for application/metrics endpoints. External TLS/access control remains operator-owned. |
| Example limits | 64 connections, 16 retained jobs, 8 queued, 2 per principal; 8192-token session reservation. These are configuration values, not a measured supported-load envelope. |

Do not change defaults to make a qualification run pass. Record the resolved
policy, context, deadlines, buffering, sampling, artifact hashes and provider
extensions in every final candidate receipt. Native B=4/B=8 experiments and
batched speculation do not imply those features are exposed by HTTP.

## Packaging and installed consumers

Use existing [release commands](releases.md) and [candidate build procedure](release-candidates.md).
No alternate build system or new dependencies are needed.

- [ ] Select an immutable candidate revision after final fixes; record clean tree,
  version, toolchain, CUDA target and model/tokenizer/MTP hashes as applicable.
- [ ] Run host, generated, install and installed C/C++ contract checks on that
  revision; retain mandatory Linux CI results and relevant Windows host checks.
- [ ] Run extracted source/embedding/SDK checks. Confirm the allowlist includes
  maintained release documentation and excludes model data, secrets and local state.
- [ ] Build the Linux serving archive on the target architecture. Preserve archive
  SHA-256, trusted `SHA256SUMS` digest, `SERVING.json`, `CUDA-PROFILE.json` and
  server/provider hashes. Packaging reproducibility is not independent CUDA
  compiler bit-reproducibility.
- [ ] Run model-backed qualification through the installed candidate bytes,
  including base ABI and optional batch/lifecycle/refill/prefill tables. CPU doubles
  and successful linkage do not qualify GPU execution.

## Endurance and revision reconciliation

| Campaign | Identity and result |
| --- | --- |
| Original mixed-cohort run | Source `6acfff2c70c1a2d53f134019ee7bd11b66d25362`; stopped early on observation drops. [Logger diagnosis](validation/observation-contention-2026-12-06.md). Remains failed. |
| Logger-fix rerun | Qualifier `e372f82104a483e669d63be47ef7137bc1ac2758`, runtime main `904fe59d0ff48b5db8193875feac5ba5de0f5cba`; 28,878.26 s, 2,040 episodes, 7,146 admitted/retired, zero observation drops. Independent grading failed: 37/340 deliberate deadline injections became cancellation. Duration alone is not a pass. |
| Corrected rerun | Runtime main `bbc84e8b659a8cee31d60fb33ff205cc5737a681` (PR #112); qualifier `4eb55bfff716bed7c874f14de6a8af52dd7f5199` (draft PR #106). **Passed (scoped):** 28,880.814 s, 2,040 episodes, 7,146 admitted/retired, 340 correctly classified deadlines and zero drops; [completed receipt](validation/cohort-endurance-2026-12-07.md). Controller recorded successful hsctl restoration at 18:06:49 CET. Final release acceptance remains separate. |

[Transport cutoff ordering](deadline-timer-ordering.md) and its
[executed receipt](validation/deadline-timer-ordering-2026-12-07.json) cover the
rounding/order fix. The first request stop cause, native seal semantics and
numerical code are unchanged. The earlier logger fix and
[logger protocol checks](formal-logger.md) address the separate observation loss.
Raw results remain immutable; neither historical campaign has been relabelled.

The corrected campaign's external controller evidence is under
`/Users/mark/artalis.io/data/ifn-cohort-soak-deadlinefix-2026-12-07/`; remote raw
artifacts are under `/data/scratch/ifn-cohort-soak-deadlinefix-20261207/` on core-1.
These are operator artifact locations, not paths required by a deployment.
The completed campaign recorded a passing post-run independent raw-wire grade.
An extra grading invocation during publication was blocked by an SSH banner
timeout; the receipt distinguishes this from the recorded grade and restoration.
Preserve source
manifests, binary/model hashes, ordered history, lifecycle records and resource
samples; publish a compact immutable receipt after grading.

PR #108's artifact-verification and namespaced completion-ID fixes, PR #110's
logger fix, PR #111's logger verification and PR #112's timer fix are included in
the corrected runtime. The qualifier branch adds test machinery; maintained
runtime, public headers and CUDA sources match that main merge. A qualifying run
must not edit these loaded bytes, change its grader or restart the worker to hide
an error. The historical singleton eight-hour receipt retains its separate scope.

Before release, reconcile the candidate against this exact revision, review any
later runtime delta, and execute affected installed-artifact checks. Documentation
and example changes do not replace the exact final archive/activation checks.

## Upgrade and rollback review

- Retain the previous verified archive, independently trusted digest, external
  configuration and immutable model files. Never overwrite the active release.
- Validate configuration compatibility using the selected package's `--check-config`
  procedure before activation. ABI-major compatibility does not guarantee that an
  older provider implements optional throughput/refill/prefill tables.
- If the previous version lacks the selected extensions, it cannot serve the same
  throughput configuration. Explicitly prepare and validate a compatible latency
  configuration before an approved rollback; never silently change request arithmetic.
- Run the existing isolated two-release activation/recovery drill on approved GPU
  capacity. Verify resolved executable paths, readiness, failed-start rollback,
  clean shutdown and private-instance cleanup. Activation has a cold-start outage.
- In-flight streams are not resumable durable jobs. Clients must treat interruption
  as failure and apply their own retry policy; no exactly-once tool execution is claimed.

## Remaining release gates

The corrected mixed-cohort endurance gate has a passing [receipt](validation/cohort-endurance-2026-12-07.md). Remaining:

1. Select the final immutable candidate, reconcile its runtime delta and integrate
   the reviewed qualification harness. No new endurance claim follows from unrelated source changes.
2. Measured load/capacity envelope on a reserved RTX: like-for-like latency,
   overload rejection, output isolation and memory trends. No new GPU run is part
   of this documentation pass.
3. Exact installed-candidate numerical/lifecycle and recovery evidence, with prior
   known model/task failures preserved rather than rewritten as passes.
4. Green required CI, reviewed release notes, immutable artifact identity and an
   explicit release decision. Do not broaden RTX results to GB10/Ampere or claim
   production batching from v0.1.0's single-stream release.

## Preparation review evidence — 6 December 2026

The documentation/configuration review found stale release-scope descriptions,
not a reason to change production defaults. The base ABI, installed C/C++ consumer
contracts, service configuration parser/template and existing package machinery
were inspected together. The docs now distinguish base singleton capacity from
optional provider cohorts, and bounded sequential prefill from concurrent GPU
prefill. Both new guides are explicitly allowlisted in the source package.

Local macOS ARM64 host checks passed:

```sh
make -j4 check install-check install-contract-check
make generated-check amalgamation-check
make release-check reference-free-check
```

All 224 local Markdown link paths in the changed/new guides resolved, and
`git diff --check` passed. These checks do not qualify Linux GPU artifacts,
performance, the running soak or a new release. No C/CUDA, public ABI, default
configuration, dependency or deployed service was changed.

## Closeout review — 7 December 2026

The operator quick guide is [serving operations](serving-operations.md). Its limit
table distinguishes parser ranges and configured defaults from measured capacity.
The supplied service example now omits disabled `REFILL`: explicit `=0` is rejected
by the current numeric parser. A CPU regression loads the actual example with
external fixture paths/credentials and checks latency, fixed throughput and
refill-throughput modes. No parser or runtime behavior is changed.

Executed closeout checks: `make service-package-check` passed on Linux AMD64
(11/11) and macOS ARM64 (8 passed, 3 Linux-only skips). The new test rejects the
original template in both default latency and fixed-throughput modes, and accepts
the corrected example in all three modes. Generated/lint checks passed with pinned
clang-format 18; all 250 relative Markdown paths in the reviewed guides resolved.
The allowlisted source archive was generated and its new operator guide checked.
No inference, service activation, upgrade or rollback drill was executed by this
documentation pass.

Release decisions require the gates above. The published v0.2.0
[qualification record](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json)
records their executed disposition and exact artifacts. Defaults/platform claims
must not be widened from CPU checks or historical receipts.

## v0.2.0 preparation

Version 0.2.0 is selected; the generated version header and embedding header
are regenerated from `VERSION`, with inference ABI major 1 unchanged. This is a
metadata-only runtime delta from the qualified engine, not a new numerical profile.
Final Linux serving-package build, installed workload/load and recovery checks
require access to the approved core-1 GPU. Do not tag or publish before those
checks pass and the exact candidate archive is recorded.
