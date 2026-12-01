# RTX 8K precision controls — 1 December 2026

The 8K code failure is sensitive to the native **weight/execution profile**.
Changing KV alone does not fix it. Both source-preserving `exact` configurations
produce all **625 HF tokens identically**, compile as C11 and pass all 48 numeric
return checks. Graphs remain enabled in every configuration. This narrows the
investigation without establishing whether the NVFP4 difference is intended
quantization loss or a kernel/packing defect. No kernel, default or golden changed.

## Controlled matrix

Same original checkpoint and exact 8K input IDs, AR, MTP disabled, greedy seed-zero
settings, context capacity 65,536, 1536-token maximum, natural EOS. Each cell has
an ordinary fresh-cache run and an observed fresh-cache run. **16 generations**
completed; every pair has identical complete tokens and finish reason. The default
configuration also matches all six saved native AR hashes for both cases.

| Weight/execution profile | KV | Code | Prose frozen checks | Identical HF code tokens |
|---|---|---|---|---|
| NVFP4 | FP8 | Fail: invalid labels, 769 tokens | Fail: below word minimum, 542 tokens | No |
| NVFP4 | BF16 | Fail: names without definitions, 145 tokens | Pass, 658 tokens | No |
| `exact` | BF16 | Pass, 625 tokens | Pass, 848 tokens | Yes |
| `exact` | FP8 | Pass, 625 tokens | Pass, 696 tokens* | Yes |

`exact` is **not all-BF16 or mathematically exact**. It preserves the checkpoint's
mixed NVFP4/MXFP8 expert representations while using BF16 dense stages, whereas
the NVFP4 profile also repacks those stages and the remaining expert formats.
A profile switch changes representations and execution paths together; these
results do not isolate one matrix, quantizer or kernel.

All prose is manually inspected and broadly coherent. *The `exact`/FP8 answer has
an awkward padding echo (“Cedar maple stone details”) despite passing mechanical
checks. Mechanical success is not a broad writing-quality guarantee. No validator,
prompt or threshold was relaxed. Failed C is rejected before execution; accepted
C passes the existing restricted grammar and independent compiler/numeric harness.

## Aligned first-divergence logits

At each boundary, the complete input and preceding generated IDs are identical
to the frozen HF reference. Native head replay writes independent buffers and
must reproduce the actual argmax. Its entire observed generation must equal the
unobserved pair. This reuses the established diagnostic mechanism rather than
adding runtime hooks.

| Case / native configuration | First differing output index (zero-based) | Native choice | HF choice | Native margin over HF choice | HF margin over native choice |
|---|---:|---|---|---:|---:|
| Code / NVFP4 + FP8 | 0 | `f` | `int` | 2.240856 | 1.081291 |
| Code / NVFP4 + BF16 | 0 | `f` | `int` | 0.585421 | 1.081291 |
| Prose / NVFP4 + FP8 | 14 | ` the` | ` thin` | 0.187551 | 0.507748 |
| Prose / NVFP4 + BF16 | 2 | ` opens` | ` at` | 0.073799 | 0.766329 |
| Prose / `exact` + BF16 | 5 | ` pale` | ` a` | 0.036257 | 0.447437 |
| Prose / `exact` + FP8 | 26 | ` cool` | ` cold` | 0.048180 | 0.000000 (HF tie) |

The code discrepancy is **not an equal-logit tie**: the default profile materially
reverses the two leading candidates before any generated suffix exists. For its
full first-step vector, diagnostic softmax-at-temperature-one total variation
against HF is **0.650666** (BF16 KV alone: **0.389110**). These are not generation
temperatures, error tolerances or universal quality bounds. Full metrics and hashes
are in the [JSON receipt](rtx-precision-controls-2026-12-01.json).

Prose takes different plausible continuations at close native decisions. One HF
comparison is an actual tie; top-k ordering must not manufacture different ranks
for equal logits. The rank regression now enforces strictly-greater-score ranking.
No code logits are captured for `exact` profiles because their complete code output
already matches HF. Matching tokens do not imply matching every logit.

Only index-zero boundaries have retained full HF vectors. Later comparisons use
its exact recorded top-ten values, with full native vectors; no full-distribution
metric is claimed there, and no vectors after different histories are compared.
HF remains the pinned original-checkpoint BF16 expansion/BF16-KV/eager reference,
not arithmetic-matched to either native mixed-precision profile.

## Execution, safety and checks

Measurement source: `32834e8a72f1a1b0c17acc93f02bb8607b7be011`.
Fresh isolated `CUDA_ARCH=120a` build on `core`; CUDA 13.5.37, RTX PRO 6000 Blackwell
Max-Q, driver 620.70.10. All native child processes exited zero; source, model,
reference, input and binary identities verified before/after. The controller
completed in 96.88 seconds including loading and analysis; this is not a throughput
benchmark. The selected GPU returned to 2 MiB / 0% utilization with no compute
process. No service stopped, global installation changed or Spark accessed.

One launch-wrapper quoting error occurred before any model execution; its log is
retained and the wrapper was corrected. An initial parallel local host check hit
an existing HTTP-budget expiry assertion; the isolated 40-test HTTP suite and the
full serial host/install/ABI run passed. No serving behavior or timeout changed.
New boundary/hash/rank/capture regressions pass, including tied-rank and malformed
receipt rejection. Sanitizer, fuzz, release-package and CI results accompany the PR.

Original logs, launch/completion records, inputs, output vectors, normalized states,
compiler artifacts, source archive and manifests remain outside Git under
`data/ifn-rtx-precision-controls-20261201` on the controller and
`/data/scratch/ifn-rtx-precision-controls-20261201` on core. Original receipts are
preserved; final analysis corrects only diagnostic tie ranking. Reproduction commands
and limits are in [the guide](../precision-controls.md).

## Next

Keep deployment defaults unchanged. A targeted head-versus-upstream ablation can
replay captured normalized states with different LM-head representations, followed
by upstream/layer comparisons only if needed. That can distinguish head quantization
from accumulated hidden-state error before proposing any kernel correction or
production precision-policy change. Broader held-out quality and performance tests
would be necessary before recommending `exact` as a general default.
