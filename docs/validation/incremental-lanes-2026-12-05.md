# M4.1 incremental lane qualification — 5 December 2026

The internal executor now exposes bounded begin/step/result/retire operations.
A terminal lane can retire its input, cancellation-control and callback borrows
while its peer continues. When all lanes retire, the same history and scratch
allocations can be reused with incremented, nonwrapping generation tickets.
Shared GPU storage and the parent lease remain owned until explicit close.

This is the lifecycle foundation, not continuous HTTP batching. No dynamic
admission while a peer remains attached, provider extension, HTTP activation,
Keel change, kernel change or numerical-profile change is included.
See the [design](../design/incremental-lane-retirement.md).

The [machine-readable receipt](incremental-lanes-2026-12-05.json) records source,
model, binary, frozen corpus and raw-result hashes. Production code is from
`69e96aa`; the corrected qualification runner is from `8b5e07b`. Native source
hashes were compared with the current checkout, not inferred from a branch name.

## Executed tests

- Full host/install/contract checks on macOS ARM64, including existing provider
  and HTTP suites. Generated amalgamation and boundary/lint checks passed.
- Real owner with labelled CPU GPU double: 100 reuse cycles, early retirement,
  peer progress, stale identity, generation exhaustion, reentry, input/output
  isolation, cancellation, unchanged allocation counts and failed synchronization
  or device restoration. Published terminal snapshots survive a later peer error.
- Linux clang ASan/UBSan executor tests passed. CPU doubles establish lifecycle
  behavior, not device arithmetic.
- Pinned TLC: 782 safe states; deliberately unsafe early release (34 states) and
  stale identity (164 states) fail as expected. Independent-retirement (62), reuse
  (127) and cleanup-recovery (25) witnesses are reachable.
- Pinned Lean 4.19.0: six theorems with no axioms, including complete C guard
  domains and basic generation arithmetic. A missing-row mutation is rejected.
  The out-of-tree output path was exercised explicitly.

## Native scope and method

RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10, CUDA 13.5.37,
sm_120a. Inkling-2-Mini model/tokenizer and the existing B2 short/long corpora are
hash-pinned. Each run loads a model once. Scenarios cover normal/reversed slots,
solo placement in either slot, cancellation of either member, and released
singleton replay. Incremental mode retains one executor across six scenarios per
prompt pair, retires each member as soon as its result is available, and asserts
that old tickets are rejected after retirement. Expected tokens are read only by
the offline validator.

Short control and incremental runs both passed 24 cohorts, 40 exact frozen member
results and four singleton replays. Incremental execution witnessed 12 early
retirements across four persistent owners. Long control and incremental runs both passed 12 cohorts, 20 exact frozen member
results and two singleton replays. Incremental long execution witnessed eight
early retirements across two persistent owners. Together, the new path passed
60 exact member results, six singleton replays and 20 early-retirement witnesses.

| Campaign | Cohorts | Exact member results | Early retirements | Total run seconds |
| --- | ---: | ---: | ---: | ---: |
| One-shot short | 24 | 40 | — | 22.89 |
| Incremental short | 24 | 40 | 12 | 22.82 |
| One-shot long | 12 | 20 | — | 293.98 |
| Incremental long | 12 | 20 | 8 | 293.98 |

These are single correctness campaigns, not repeated performance benchmarks. Run durations include loading, prefill, generation and all lifecycle
operations; they are not decode throughput measurements.

## Tooling failures and recovery

The initial short control exited native execution successfully, but a Python
import typo prevented receipt validation. That receipt is preserved; the control
was rerun after fixing the selector. A CPU regression now exercises the runner's
actual default/incremental dispatch and prevents an inherited environment flag
from silently changing modes. The Lean mutation check initially failed for an
out-of-tree working directory; this was corrected and rerun. Neither issue changed
kernel arithmetic, goldens or the strict frozen-corpus validator.

## Reproduction

Use `make batch-executor-check formal-lanes-check` with the existing pinned
TLC/Lean environment. Build native with
`make -j8 CUDA_ARCH=120a .build/batch-executor-native`. Invoke
`tools/run_batch_executor.py MODEL --gpu UUID --baseline FROZEN_CORPUS --out NEW_DIR`
under `tools/run_cuda_smoke.py`, adding `--incremental` and optionally
`--long-output`. Frozen inputs must match the pinned receipts; no performance
promotion is implied. External raw logs and token receipts remain outside Git at
the paths in the JSON report.

## Service restoration

vLLM was stopped through hsctl only after its queue was idle, then started again
through hsctl after every qualification process exited. The restoration job and
final HTTP health evidence are retained in the external evidence directory. No
Inkleberry deployment, power/clock change or unrelated process termination occurred.
