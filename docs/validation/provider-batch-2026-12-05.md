# M2 provider batch qualification — 5 December 2026

The optional discovered provider extension passes the frozen B2 MMA corpus on
core-1 through a real shared provider library. The source manifest matches the
implementation committed as `4a8a399`. Base ABI layouts, kernels, arithmetic and
singleton goldens were not changed.

| Corpus | Cohorts | Member results | Token events | Result |
| --- | ---: | ---: | ---: | --- |
| Short | 24 | 40 | 2,664 | Exact frozen token sequences |
| Long | 12 | 20 | 64,540 | Exact frozen token sequences |

Schedules include normal/reversed member order, either prompt alone at the same
physical MMA width, and cancellation of either stream. Natural long outputs have
3,411 / 5,247 / 2,720 / 3,733 tokens. Requests cannot close while attached; cohorts
close and recreate repeatedly on the same loaded model/session. Expected tokens
are checked offline, never supplied to execution.

Hardware: RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10,
CUDA 13.5.37, GCC 13.3.0, sm_120a. Model/tokenizer hashes, binary and source
hashes, original frozen-corpus identities, raw receipt hashes and bounded formal
results are in the [machine-readable receipt](provider-batch-2026-12-05.json).
17.4 s short / 263.0 s long are complete run durations, including loading and all
scheduled cohorts; they are not decode throughput measurements.

## Executed checks

- Full host `check install-check install-contract-check` on macOS ARM64.
- Installed C11/C++11 consumers and additive ABI layout assertions.
- Real-provider CPU tests: explicit profile admission, budget/allocation failure,
  unaligned strided records, independent streaming/cancellation, stop filtering,
  concurrent cancellation before prefill/after generation, immutable results,
  retained failed close and cleanup retry.
- Linux clang ASan/UBSan: `infer-batch-check infer-check`, leak detection enabled
  by the platform default. CPU native doubles, not GPU arithmetic tests.
- Lint, reference-free build and extracted distribution/reproducibility checks.
- Bounded provider TLA+ extension: safe model, incompatible-profile rejection,
  early-detach/profile-bypass negative cases and successful retirement after
  cleanup failure. Existing M1 retirement extension also rerun. Existing Lean
  protocol proofs remain in mandatory CI; no new parallel proof framework.
- Real GPU provider qualification with unchanged inputs and source manifests.

The first two preliminary harness attempts did not pass: one rejected a malformed
chat record, and one compared different chat templates. Correcting the consumer's
record and explicit template settings resolved both. No production arithmetic,
tokenizer implementation or frozen expected sequence was altered. Rejected run
receipts are retained alongside the passing evidence.

## Reproduction

With an approved idle GPU, external model and the recorded frozen baselines:

```sh
PATH=/usr/local/cuda/bin:$PATH python3 tools/run_batch_executor.py "$MODEL" \
  --provider --gpu "$GPU_UUID" --baseline "$SHORT_BASELINE" --out "$NEW_SHORT_OUTPUT"
PATH=/usr/local/cuda/bin:$PATH python3 tools/run_batch_executor.py "$MODEL" \
  --provider --long-output --gpu "$GPU_UUID" --baseline "$LONG_BASELINE" --out "$NEW_LONG_OUTPUT"
```

The runner checks model/baseline identities, builds the shared-provider consumer,
checks idle-GPU admission and verifies exact outputs, schedules and unchanged
source/binary hashes. Outputs must be new directories. It does not manage services.
The external controller paused/restored vLLM exclusively through `hsctl`.

## Limits and operational notes

This qualifies optional fixed B2 greedy MMA AR provider integration on the tested
RTX. HTTP batching, wider/dynamic cohorts, provider speculation, cross-device
qualification, CUDA sanitizers and new throughput claims are outside this result.

One early installed-consumer target accidentally used `/usr/local` and copied SDK
artifacts before failing on pkg-config permissions. The target now explicitly
uses `.build/stage`; later install and custom-path checks passed. No global
cleanup was attempted because pre-existing SDK files must not be deleted blindly.
