# Provider lane refill — 5 December 2026

The optional public table `IFN_INFER_EXT_BATCH_REFILL_API` version 1 (ID 6)
exposes native refill through generation-scoped begin/admit/step/retire. Existing
base, batch-v1 and immutable-index lifecycle tables keep their layouts and
contracts. [Design and ownership contract](../design/provider-lane-refill.md).

Scheduling remains caller-owned. Quantization, model geometry, kernels, native
execution, singleton runtime, HTTP and Keel are unchanged. Sequential prefill
pauses peers; this does not enable HTTP refill or establish latency fairness.

## Executed native qualification

Implementation `2081f6bcc1785bfaadf649cec7e5826f7e0bf020`, clean sm_120a build,
core-1 RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10,
CUDA 13.5.37. The same pinned external Inkling-2-Mini weights/tokenizer and frozen
B2 short/long corpora were used. All 1,515 packaged source files were also checked
against the exact Git archive after qualification. Manifests identify the client,
provider, model, input, source and raw receipts; [JSON evidence](provider-lane-refill-2026-12-05.json).

| Check | Short campaign | Long campaign |
| --- | ---: | ---: |
| Existing frozen provider results | 40 | 20 |
| Additional refill results | 32 | 16 |
| Refill admissions while peer active | 16 | 8 |
| Captured token events | 3,996 | 94,770 |
| Process exit | 0 | 0 |

Both campaigns passed. Each new schedule exercises both physical slot positions:
complete/retire/close a one-token member, refill/cancel/retire/close another, then
refill with a full response. Tickets advance through three generations; stale
retirement fails, peers cannot advance during admission, output counts reconcile,
and each published execution profile is checked before releasing borrowed spans.
Full peer/refill token sequences match the frozen profile corpus exactly.

The established public lifecycle corpus still covers solo/reversed membership,
request cancellation, independent terminal publication and early request close.
Expected tokens enter only the offline validator. Actual provider finish enums
are checked separately from native-engine enums; the shared refill scorer only
compares real recorded rows, never synthesizes executed results.

These are correctness campaigns, not throughput or peak-memory experiments.
Their elapsed times include loading, validation and sequential prefill. No
performance, other-device or scheduling-fairness promotion is claimed.

## Host, fault, compatibility and protocol checks

Executed: `make check install-check install-contract-check`, lint, extracted
source/C/C++/runtime release checks, and isolated Linux clang ASan/UBSan and TSan
provider tests. ASan/UBSan also ran the installed C11/C++11 consumers. These tests
use a labelled native double, not GPU numerical evidence.

CPU coverage includes 100 refill generations per slot, stable host accounting,
occupied/invalid/profile/state rejection before native work, immutable completed
peers, stale/reserved tickets, callback reentry, admission after idle, cancellation
while admission is paused, unexpected native preflight rejection, device/result
failure, retained close failure and recovery. Once provider acceptance occurs,
the nonzero output ticket denotes retained ownership even on error; no unsafe
rollback of request phase or concurrent cancellation occurs.

Installed consumers assert the old table layouts, 16-byte ticket offsets and
48-byte refill table, negotiate discovery/extent/version, exercise both old
lifecycle families and the new refill schedule, and reject mixed lifecycle use.

`ProviderRefill.tla` extends the existing native LaneRefill domain. TLC explored
24,708 safe states; unsafe detach and stale-ticket mutants failed as expected.
Active-peer refill, accepted failure without native attachment, and cleanup
recovery witnesses were reached. Two axiom-free Lean theorems check completeness
and safety of the actual C ticket-lookup truth table; a missing row must fail.
Existing native generation/admission, cancellation/seal and fixed-provider proofs
retain their scopes. This is bounded protocol/guard verification, not arbitrary
C/CUDA or numerical proof.

## Corrections retained in evidence

Full host/CI checks found the new ticket helper unused in CPU-only amalgamation.
It is now excluded from that configuration, following the existing modular/CUDA
pattern; modular/CUDA predicate semantics are unchanged. CI also found that the
Lean negative test needed its temporary directory as the compilation working
directory when proof output is outside the checkout. The corrected runner was
exercised with real external output. Neither correction changed kernels, native
arithmetic, expected tokens or goldens. Original failure logs are retained outside
Git alongside passing receipts.

## Reproduction and limits

Build: `make -j8 CUDA_ARCH=120a .build/infer-batch-native-shared`.
Under `tools/run_cuda_smoke.py` and an explicitly approved idle GPU UUID, run:

```sh
python3 tools/run_batch_executor.py MODEL --gpu UUID \
  --provider --refill --baseline FROZEN_SHORT --out NEW_OUTPUT
# Repeat with --long-output and the frozen long baseline.
```

The runner verifies model, corpus, prompts, executable/provider and source hashes.
Record the exact source revision separately for archive builds. Raw receipts,
source attestation and logs are at `/data/scratch/ifn-provider-refill-20261205` and
the local directory in the JSON receipt. vLLM is restored through hsctl after
qualification. No persistent inference-service configuration is changed.

HTTP remains on fixed membership. Connecting its scheduler to the new table is
the next milestone; chunked prefill and latency fairness remain separate work.
