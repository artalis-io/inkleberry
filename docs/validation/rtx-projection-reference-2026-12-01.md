# RTX first-projection reference — 2026-12-01

The initial projection difference is reproduced by changing represented weight
operands. Its arithmetic residual is tiny in comparison: **0.001299% of the
observed cross-profile delta by L2 norm**. Independent CPU decoding matches every
captured prepared weight, and no output coordinate exceeds the predeclared
FP32 roundoff guard. This provides no evidence of a large preparation-decoding or
first-GEMM arithmetic defect in this case. It does not certify the quantizer's
choices relative to the original weights or explain all later model differences.

## Measured result

The entire 6,552 × 2,304 prepared matrix is checked per profile, and all 6,552
first-token output coordinates are compared against a scalar FP64 reference.
The two KV settings give identical first-operator operands and outputs for each
weight profile, so the table combines them without counting them as independent
weight representations.

| Weight representation | Prepared elements checked per profile | Output maximum absolute residual | Output RMS residual | Relative L2 residual | Guard violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4, FP8/BF16 KV | 15,095,808 | 2.59178e-5 | 3.21514e-6 | 1.85898e-6 | 0 / 6,552 |
| native exact/BF16 dense, FP8/BF16 KV | 15,095,808 | 3.45411e-5 | 4.03826e-6 | 2.33137e-6 | 0 / 6,552 |

The worst output row is 3277 in both representations. Actual residuals use at
most 0.7073% and 0.9387% of the conservative per-coordinate guard respectively;
the guard is not a task-quality tolerance. Complete metadata, alpha bits, hashes
and residual summaries are in the [JSON receipt](rtx-projection-reference-2026-12-01.json).

| First-projection NVFP4 minus exact | RMS |
| --- | ---: |
| Observed GPU output delta | 0.08541732839 |
| Predicted delta from represented operands | 0.08541752971 |
| Remaining arithmetic delta | 0.000001109422 |

Both comparisons at fixed KV precision produce these same values. All four FP16
input vectors have the same SHA-256. Thus the represented-weight calculation
accounts for this measured initial projection delta to a much tighter scale than
the 4.93% relative L2 difference found by the previous layer trace. Do not equate
these different denominators: one compares arithmetic residual with the observed
profile delta; the other compares the profile delta with the exact-profile output.

## Execution and provenance

- Measurement source: `33d774f` (full SHA in the receipt). Later changes add a
  cross-profile operand guard and remove whitespace; the completed campaign's
  hashes were independently reconciled against that new guard too.
- `core-1`, approved RTX PRO 6000 Blackwell Max-Q GPU0, native sm_120a; CUDA
  13.5.37, GCC 13.3.0, driver 620.70.10. The isolated scratch filesystem had
  3.2 TiB available before the campaign. No host configuration or service changed.
- Same audited original checkpoint, tokenizer and exact 8,197 prompt IDs as the
  head/layer studies. Context capacity 65,536, eager, greedy, MTP off.
- Four profiles × three fresh-cache runs = **12 one-token generations**. Each
  profile has one unobserved and two observed runs. Every entire layer trace,
  final normalized batch and selected token matches its prior capture. Both
  repetitions have identical packed source, scales, prepared matrix, input,
  output and operator metadata.
- Each profile's reference is computed once from those repeat-verified operands.
  Every prepared element is checked byte-for-byte, including signed zero.
  `reference.f64` and `bounds.f64` are retained alongside the raw snapshots.
- Four guarded native subprocesses exited zero; completed campaign wall time
  was 61.71 seconds including model loading, hashing and CPU analysis. This is
  not an inference throughput benchmark. GPU0 returned to 2 MiB, GPU1 remained
  at 26 MiB and no compute processes remained. No Spark was accessed.
- Native `exact` retains mixed expert precision. This is an operator diagnosis,
  not an all-BF16 model comparison, end-to-end quality pass or default change.

Raw source archive/manifest, model-derived operator snapshots, complete traces,
reference vectors, logs and controller stay outside Git under
`/data/scratch/ifn-rtx-projection-reference-20261201` on core-1. Source, controller,
complete report and logs are also retained locally at
`/Users/mark/artalis.io/data/ifn-rtx-projection-reference-20261201`.
See the [reproduction and reference-method guide](../projection-reference.md).

## Conclusion and limits

The first-projection discrepancy is dominated by represented operands, with no
large arithmetic or preparation-decoding mismatch observed. Correct decoding of
a packed matrix does not prove that its scales, codes or quantization policy are
optimal or intended. Nor does an accurate first GEMM qualify controllers, routers,
experts, subsequent layers or generated-code quality.

Keep kernels and goldens unchanged. A useful next step is a bounded precision
trade-off study using existing dense FP8/BF16 modes: check held-out code/prose
quality and RTX throughput before choosing a production precision policy. This
experiment itself changes no defaults and claims no performance improvement.
