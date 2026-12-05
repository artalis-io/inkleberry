# Native lane refill — 5 December 2026

The private executor can admit a new explicit-profile request into a vacant lane
at a synchronized boundary while its peer remains attached. Scheduling chooses
membership; the executor enforces ownership and runs the existing prefill/forward
adapters. [Design and failure contract](../design/native-lane-refill.md).

No quantization policy, model geometry, kernels, forward mathematics, singleton
runtime, provider tables, HTTP implementation or Keel changed. A lane retains its
physical B2 MMA profile regardless of membership. Sequential prefill pauses the
peer; chunked prefill, fairness and serving admission remain subsequent work.

## Executed native qualification

Source `c437ab59efb5a493ad07c0f252ae29d1be3c8bbf`, clean sm_120a native build,
core-1 RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10,
CUDA 13.5.37. The same pinned external Inkling-2-Mini weights/tokenizer and frozen
B2 short/long baselines were used. Exact source, executable, model, input and raw
receipt identities are in the [JSON receipt](native-lane-refill-2026-12-05.json).

| Check | Short campaign | Long campaign |
| --- | ---: | ---: |
| Existing frozen member results | 40 | 20 |
| Additional refill member results | 32 | 16 |
| Admissions while peer active | 24 | 12 |
| Post-cleanup singleton replays | 4 | 2 |
| Captured token events | 3,996 | 91,921 |
| Process exit | 0 | 0 |

Both campaigns passed. Each new schedule exercises both physical lane positions:
start a peer, admit/retire a one-token request, admit/cancel/retire another, then
admit a full response in the same slot. Stale tickets are rejected, peer callback
counts cannot advance during admission, output/usage counts reconcile, and full
peer/refill sequences match the frozen profile corpus exactly. The established
incremental corpus still covers solo/reversed lanes, cancellation and repeated
empty-cohort reuse. Singleton sequences before and after ownership match.

These are correctness campaigns, not throughput experiments. No performance
promotion, peak-memory bound, other-device qualification or scheduling-fairness
guarantee is claimed. No device allocation was added to the admission path.

## Host, failure and protocol checks

Executed: host `make check install-check install-contract-check`, lint, source/SDK
release checks, and isolated Linux clang ASan/UBSan `batch-executor-check` with all
owner/host objects instrumented. CPU tests use a labelled device/forward double;
they cannot qualify GPU arithmetic. They cover 100 refill generations per lane,
stale IDs, occupied/invalid/profile/bounds/exhaustion rejection, callback reentry,
unchanged peer records, prefill cancellation, persistent session cancellation,
allocation counts and retained tickets/borrows after clear/copy/sync/restore
failure. Accepted failure poisons reuse and requires explicit close.

`LaneRefill.tla` extends the existing retirement model: 1,910 safe states, expected
occupied-slot, unsynchronized-admission and peer-clobber failures, plus active-peer
refill and failed-cleanup recovery witnesses. Eight Lean theorems check exhaustive
C guard lookup/retirement/admission tables and generation arithmetic, with no
axioms and a missing-row rejection. Existing lane and whole-owner protocol checks
also passed. These are bounded protocol and guard results, not a proof of arbitrary
C/CUDA or numerical correctness.

## Retained failures and reproduction

The first short run exited 0 but its new validator incorrectly used provider
terminal enum 2 for the native engine's length enum 0. The validator and fixture
were corrected; the repeated native run produced a **byte-identical raw receipt**.
No expected token, runtime behavior, kernel or golden was changed. That failed
validation and its original manifests/logs remain in external evidence.

CI caught a size_t narrowing warning in the new MSVC test counter, then the old
whole-owner source mapping still referencing that test's previous hash. The type
and reviewed mapping were corrected; no production numerical change was involved.

Build: `make -j8 CUDA_ARCH=120a .build/batch-executor-native`. Run
`tools/run_batch_executor.py MODEL --gpu UUID --refill --baseline BASELINE --out OUT`
under `tools/run_cuda_smoke.py` with the approved idle GPU UUID. Add `--long-output`
for the frozen long baseline. OUT must be new. The source guard checks the pinned
model, baseline, prompt, binary and source identities before/after execution.
Expected tokens enter only the offline validator.

Raw receipts and logs are retained outside Git in
`/data/scratch/ifn-native-refill-20261205` and the local directory in the JSON
receipt. vLLM is restored through hsctl after qualification; no service-manager,
production deployment or persistent model configuration change is included.
