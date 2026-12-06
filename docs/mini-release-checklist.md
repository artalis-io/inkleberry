# Mini batching release candidate checklist

Reviewed 6 December 2026 against main merge
`ca7e4610c33a9b9ff016af53744d84d846de457e`. This is release preparation, not
release approval. `VERSION` remains 0.1.0; no new tag, archive or deployment is
created by this checklist. [Evidence index](release-readiness.md) distinguishes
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
| Refill | `INKLEBERRY_SERVE_REFILL=0`; opt-in requires throughput. |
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

The current eight-hour campaign pins
`6acfff2c70c1a2d53f134019ee7bd11b66d25362`. It stopped early on dropped observation
records; see the [diagnosis](validation/observation-contention-2026-12-06.md).
A passing rerun, independent grader, resource trends, ordinary-request success,
intentional-failure disposition, shutdown and cleanup evidence remain required. Keep raw artifacts external and link
an immutable compact receipt; intermediate progress is not a passing result.

PR #108 subsequently fixed request-level artifact-verification requirements and
namespaced completion IDs. Its merge is
`ca7e4610c33a9b9ff016af53744d84d846de457e`. Keep that regression/CI evidence distinct
from the older soak. For the selected release, review the complete source delta,
run affected installed-artifact checks and record whether a further endurance run
is required. Do not silently relabel the old run as current-source qualification.
The historical singleton eight-hour receipt remains valid only for its own scope.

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

1. Final independently graded mixed-cohort endurance receipt and source-delta review.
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
