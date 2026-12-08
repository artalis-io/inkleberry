# Explicit MTP1 native executor qualification — 8 December 2026

The production native owner at `db300e6` passed the unchanged frozen B2 MMA
short and long token corpora on core-1's RTX PRO 6000 Blackwell. This is executor
correctness evidence, not an HTTP performance or endurance claim.

| Campaign | Cohorts | Member results | Singleton replays | Result |
| --- | ---: | ---: | ---: | --- |
| Existing AR control | 24 | 40 | 4 | Pass |
| Explicit MTP1 | 24 | 40 | 4 | Pass |
| Incremental MTP1 | 24 | 40 | 4 | Pass, 14 early retirements |
| Long-output MTP1 | 12 | 20 | 2 | Pass |

Lane reversal, solo occupancy, cancellation and natural complete/capped output
retain the frozen tokens. Incremental owners remain loaded between empty cohorts.
The long corpus is the existing JSON/copy/code/extraction workload, not new goldens.
Every runner verified checkpoint/tokenizer identities, hashed the draft weights,
and verified that binaries and sources remained unchanged during execution.

The existing Cohort TLA+ safety case, deliberate early-free counterexample,
recovery witness and new fifth-allocation witness passed with pinned TLC 1.7.4.
This covers retained resources; it does not prove CUDA numerical computation.
CPU regressions cover every one of five allocation/free failures and verified
prefix truncation, EOS, cancellation and output budgets.

vLLM was paused and restored through hsctl only after verified idle admission.
Restoration returned HTTP 200, active/running, zero restarts. No driver, power,
clock, CUDA kernel, quantization or frozen token changes were made.

Full receipts: [machine-readable report](mtp-executor-2026-12-08.json).
Raw artifacts remain outside the repository in
`/data/scratch/ifn-mtp-executor-20261208` and the controller's matching external
data directory. Provider and HTTP promotion have their own qualification gates.
