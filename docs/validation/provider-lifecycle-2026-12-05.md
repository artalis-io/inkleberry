# M4.2 provider lifecycle qualification — 5 December 2026

The optional discovered provider lifecycle table adds begin/step/retire to an
existing fixed-membership batch child. Terminal member results become available
independently. After native retirement succeeds, callers can close finished
requests and release their callback contexts before advancing peers.

The base ABI, synchronous batch-v1 table and ownership contract remain unchanged.
There is no HTTP integration, dynamic admission, refill, Keel change, kernel
change or numerical-profile change. See the [contract](../provider-incremental-lifecycle.md).

The [machine-readable receipt](provider-lifecycle-2026-12-05.json) records exact
source, model, tokenizer, client, shared provider and frozen-corpus identities.
The production/native implementation is from
`fa7372386fa5ba2bf021c8bf76b3eb5376ceda56`; the later correction is a CPU-test
expected-status cast for MSVC. Native input hashes were compared with the current
checkout, and both client and loaded-provider-library hashes are rechecked after
execution. Expected tokens stay in the offline validator.

## Executed checks

- Full host/install/contract suite on macOS ARM64, including old HTTP/provider
  regressions and installed C11/C++11 consumers exercising both execution modes.
- Real provider with labelled CPU execution doubles: repeated child lifecycles,
  early member close/free, cancellation races during begin/step, stop/callback
  filtering, peer failure, failed native result lookup, failed retirement,
  immutable published snapshots, close/abort and retained cleanup retry.
- Linux clang ASan/UBSan and TSan provider checks passed. CPU doubles qualify
  lifecycle/concurrency behavior, not GPU arithmetic.
- Bounded TLC refinement: 4,352 safe states; unsafe detach is rejected (116 states).
  Independent request close (213), partial-child abort (762) and failed-cleanup
  recovery (2,110) witnesses are reachable. Existing native guard Lean and base
  cancellation/seal proofs retain their scopes; this model adds no new Lean axioms.

## Native method

RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10, CUDA 13.5.37,
sm_120a. The model/tokenizer and original short/long B2 corpora are hash-pinned.
Normal/reversed membership, solo requests and independently cancelled streams
use the real shared provider and public-only client. Each campaign loads a model
once. Incremental mode inspects per-request results, validates borrowed profile
spans before close, retires and closes early members, and then advances peers.
Receipts retain owned scalar results and output tokens; no borrowed result span
is used after request close.

The legacy control and incremental short campaigns each passed 24 cohorts and
40 exact frozen results. Incremental short execution witnessed 12 early
retirements. Long execution passed 12 cohorts and 20 exact results, witnessing eight early
retirements. Together the incremental provider passed 60 exact member results,
67,204 token events and 20 early retirements.

| Campaign | Cohorts | Exact member results | Early retirements | Total seconds |
| --- | ---: | ---: | ---: | ---: |
| Legacy short control | 24 | 40 | — | 17.34 |
| Incremental short | 24 | 40 | 12 | 17.34 |
| Incremental long | 12 | 20 | 8 | 262.22 |
These are correctness campaigns, not repeated decode throughput benchmarks.

## Reproduction and limits

Build `make -j8 CUDA_ARCH=120a .build/infer-batch-native-shared` from the exact
source. Run `tools/run_batch_executor.py MODEL --provider --lifecycle --gpu UUID
--baseline FROZEN_CORPUS --out NEW_DIR`, under the existing guarded
`tools/run_cuda_smoke.py`, adding `--long-output` for the frozen long corpus.
The runner records and verifies both the executable and loaded shared provider.
Raw receipts and logs remain outside Git at the paths in the JSON report.

MSVC initially rejected signedness in a new regression's expected-status
comparison. The assertion was corrected to use the ABI status type; runtime,
mathematics and strict validators were unchanged.

HTTP continues to use the M3 synchronous path. Provider-side independent retirement
is the prerequisite for the next serving integration; it does not itself enable
continuous admission, a new numerical profile or an automatic deployment.

Injected device failures and partial-child close/abort control flow were exercised
with CPU doubles. The native frozen corpus exercises per-member terminal retirement
and peer continuation; it does not inject GPU faults or qualify unresponsive-kernel
recovery.

The idle vLLM service was stopped and restored exclusively through hsctl. Start-job
and final readiness evidence are retained alongside the external receipts. No
Inkleberry service deployment, GPU power/clock change or unrelated process
termination was performed.
