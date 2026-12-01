# Observed prefill and sustained decode — 1 December 2026

Native synchronized phases are now measured directly. **The complete quality matrix does not pass.** Exact-copy cases qualify; C-generation and some prose cases do not. Failed cases retain diagnostic timings but have no qualified decode rate. Kernels, runtime defaults and numerical goldens are unchanged.

## Method

Inkling-2-Mini NVFP4, FP8 KV, CUDA graphs, temperature zero, top-p 0.95, seed zero, 65,536-token session capacity. AR has no MTP; fixed uses four drafts; adaptive uses seven drafts, threshold 0.8 and prompt lookup. Each device/profile loads once and executes nine cases, each with one warmup and five measured repetitions; cache state is reset between requests. Prompts are actual text calibrated with the public tokenizer, not synthetic KV allocation. The 8K/32K prompts use repeated neutral background-text padding before the task; they are not representative real-world documents.

Prefill spans the existing synchronized zero-progress through full-prompt observer. It includes the final prompt/logits pass and queued setup, and is not isolated kernel time. Post-prefill spans that boundary through generation and stream finalization. Decode = `(generated_tokens - 1) / post_prefill_seconds`; the first predicted token belongs to prefill, while token delivery/drain overhead remains included. This avoids dropping an entire speculative first verification burst from the denominator. Setup + prefill + post-prefill reconciles with total time on every retained row.

The preferred output range is 512–1,024 tokens, with a predeclared 1,536-token budget to avoid truncation. No EOS suppression is used. All 64 copied lines must match; all 48 requested C functions must be present in valid restricted C syntax. Prose has length, paragraph, completion, repetition and manual review. Full distributions, input hashes, token counts, acceptance and receipt identities are in the [JSON report](sustained-phases-2026-12-01.json).

## Exact-copy sustained decode

Tokens/s, median of five measured runs. All cells emit 897 tokens and reach EOS. These repetitive, prompt-contained outputs are particularly favorable to lookup; do not generalize them to ordinary language or coding throughput.

| GPU / actual prompt tokens | AR | Fixed (4) | Adaptive (7 + lookup) |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q / 949 | 226.9 | 626.8 | 859.5 |
| RTX PRO 6000 Blackwell Max-Q / 8199 | 218.5 | 606.6 | 835.6 |
| RTX PRO 6000 Blackwell Max-Q / 32773 | 197.8 | 568.8 | 806.5 |
| DGX Spark GB10 / 949 | 67.3 | 141.9 | 178.2 |
| DGX Spark GB10 / 8199 | 64.2 | 135.6 | 174.0 |
| DGX Spark GB10 / 32773 | 56.1 | 127.4 | 166.3 |

## Directly observed prefill

Prompt tokens/s for the same exact-copy cases, median of five runs. These replace prompt/TTFT approximations for this workload; they are still whole synchronized native phases rather than isolated GPU kernels.

| GPU / actual prompt tokens | AR | Fixed (4) | Adaptive (7 + lookup) |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q / 949 | 9,514.3 | 8,821.8 | 8,789.5 |
| RTX PRO 6000 Blackwell Max-Q / 8199 | 10,474.0 | 9,697.4 | 9,647.3 |
| RTX PRO 6000 Blackwell Max-Q / 32773 | 9,629.4 | 8,888.4 | 9,009.1 |
| DGX Spark GB10 / 949 | 2,299.0 | 2,183.9 | 2,160.6 |
| DGX Spark GB10 / 8199 | 2,695.5 | 2,547.5 | 2,541.3 |
| DGX Spark GB10 / 32773 | 2,562.5 | 2,422.6 | 2,416.0 |

## Prose and code quality

| Device | Profile | Short prose | 8K prose | 32K prose | C generation |
|---|---|---|---|---|---|
| RTX PRO 6000 Blackwell Max-Q | ar | Unqualified | Unqualified | 197.8 tok/s (636 tokens) | All three lengths unqualified |
| RTX PRO 6000 Blackwell Max-Q | fixed | Unqualified | Unqualified | 205.8 tok/s (620 tokens) | All three lengths unqualified |
| RTX PRO 6000 Blackwell Max-Q | adaptive | Unqualified | Unqualified | 225.3 tok/s (610 tokens) | All three lengths unqualified |
| DGX Spark GB10 | ar | Unqualified | 64.3 tok/s (667 tokens) | 56.3 tok/s (608 tokens) | All three lengths unqualified |
| DGX Spark GB10 | fixed | Unqualified | 51.1 tok/s (733 tokens) | 46.6 tok/s (652 tokens) | All three lengths unqualified |
| DGX Spark GB10 | adaptive | Unqualified | 63.7 tok/s (753 tokens) | 56.6 tok/s (617 tokens) | All three lengths unqualified |

Short prose includes an unrequested privacy-refusal/commentary preamble, despite passing mechanical length checks. The report preserves both automatic and final reviewed qualification. RTX 8K prose is coherent but misses the frozen minimum word count; GB10 results are evaluated independently in the table. C generation refuses/abbreviates the short task, prefixes functions with labels such as `f00:` (invalid at file scope), or emits names without function definitions. Those labels are not stripped to manufacture a pass. The 32K prose is manually inspected for coherence and task completion; this is narrow evidence, not broad model-quality certification. Different profiles can emit different prose/token counts, so the prose rates are not a controlled identical-token speedup.

## Provenance and attempts

The measurement binary was built at `02cf5be9436df91a312da9a8f8a02210a5a0a14d`. The final runner/analysis is `8fc56fe16b097ab706502ab301c931aaa2df6f78`; native C/runtime/kernel inputs are unchanged between them. The original AR/fixed RTX receipts retain their original source associations; the adaptive rerun and GB10 use the corrected runner. Artifact and archive inventories are independently recorded, not claimed as signed build attestations.

RTX builds use `/usr/local/cuda/bin/nvcc` 13.5.37, `CUDA_ARCH=120a`, driver 620.70.10; GB10 uses toolkit 13.0.88, `CUDA_ARCH=121a`, driver 580.178.04. A different `nvcc` on the controller shell PATH is not the compiler used by Make. Model/tokenizer/MTP hashes are identical across devices and verified before/after each profile. The pre-existing installed counter executables are separately hashed.

An initial caller attempt failed before generation because the existing controlled-generation API requires a cancellation callback. Only the test caller was corrected. A later RTX adaptive attempt emitted all 54 rows and exited zero, but terminal RSS sampling failed. That attempt is preserved externally and excluded from the final timing comparison. The replacement accepts an omitted final RSS sample only after all 54 rows and verified zero exit within five seconds; all other sampling failures remain fatal. The rerun records that omission explicitly. No quality-failing case was selectively retried or rewritten.

Final matrix: 324 generations including 54 warmups, with five measured repetitions per case. Including the preserved telemetry-failed adaptive attempt, 378 native generations actually ran; the pre-generation control failure adds none. All final native processes exit zero; the quality-aware runner exits nonzero where tasks fail. Research collection continues only complete, instrument-valid quality failures and never relabels the matrix as passing.

Raw receipts, full outputs, earlier failed attempts and source archives remain outside Git under `data/ifn-phase-sustained-20261201` on the controller and `/data/scratch/ifn-phase-sustained-20261201` on the measured hosts. No model payloads are committed. These are native phase measurements, not new HTTP latency or multi-tenant serving qualification.

## Resource and operational checks

Profiles run sequentially AR/fixed/adaptive in a fixed case order, not randomized or clock-locked. Five-sample p95/p99 values are descriptive maxima, not reliable population tail-latency estimates. Whole-campaign sampled peaks include warmups/loading and can miss transient peaks. GB10 has unified memory: unavailable per-device VRAM is null, never zero. Resource distributions and available system-memory headroom are retained in JSON. No clocks, power limits or tuning policies changed.

| Device | Profile | Sampled peak RSS MiB | Sampled peak dedicated VRAM MiB | Minimum available system memory MiB |
|---|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q | ar | 12200 | 17192 | N/A |
| RTX PRO 6000 Blackwell Max-Q | fixed | 12830 | 19161 | N/A |
| RTX PRO 6000 Blackwell Max-Q | adaptive | 13622 | 17684 | N/A |
| DGX Spark GB10 | ar | 18236 | N/A — unified | 100590 |
| DGX Spark GB10 | fixed | 18817 | N/A — unified | 99905 |
| DGX Spark GB10 | adaptive | 18862 | N/A — unified | 100157 |

Only the approved primary Spark Qwen service was temporarily stopped; the controller restores it in `finally`, verifies readiness, the expected model alias and unchanged unit hash. Cursus on port 8080 and the second Spark remain running. Final checks passed: Qwen health 200, expected model alias, unit unchanged, zero service restarts, and Cursus readiness 200 on both Sparks. The secondary Qwen start time remained unchanged. Collection and restoration took 48.3 minutes. The JSON operational-success flag is true; overall passed remains false because task quality fails.

Host/build, installed consumers, ABI contracts, observer/grader regressions, lint, reference-free packages, extracted releases, ASan/UBSan and modular/amalgamated fuzz smoke were executed locally. CI and final operational evidence must be read with this report; see the PR for current Linux/Windows checks. No Ampere or new Windows GPU run is part of this matrix.

Keep AR as the conservative default. The immediate quality follow-up is to compare the frozen refusal/formatting cases against the same checkpoint in a trusted reference before considering any numerical or kernel change.
