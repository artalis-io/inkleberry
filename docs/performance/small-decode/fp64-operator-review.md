# Small accelerated arithmetic review

18 December 2026 · RTX PRO 6000 Blackwell Max-Q · CUDA 13.5 · native NVFP4x4

**Decision pending.** Keep both original exact comparisons and their failures
visible. These measurements explain the two fixtures. They do not set a
tolerance, promote a profile, or qualify all input distributions.

## Reference and scope

[The diagnostic](../../../test/inkling2_small_fp64.py) runs the original
synthetic inputs using the CUDA scalar and grouped paths and computes
closed-form FP64 references independently of either kernel. The analysis
uses NumPy on the research host only. The plain and shared QKV builds
gave identical reports apart from library hashes. The expert result
SHA-256 starts with b846ccd607b9, the same as the original refill probe.

The attention fixture has 101 positions, zero queries, keys, sink and gate
logits, and a single nonzero output channel. Static convolution divides by
sqrt(5). Value normalization adds 1e-6 to the mean square. At position i,
the reference is the cumulative sum of signs divided by
2 × (i + 2) × sqrt(1 + 5e−6). The sink adds one position.

Each of 129 expert inputs has value i + 1 in column i mod 11 and zeros
elsewhere. One active expert has coefficient one. Gate and up weights at
these coordinates are one times the actual binary32 outer scale.
All 2,304 hidden channels have the same clipped sigmoid-gated activation.
The two alternating down weights are 1 and 1.5 times the outer scale.
All repeated channels were checked before compressing to 258 values.
There is no sampling of rows.

## Error distribution

Each cell gives p50 / p95 / p99 / maximum. Relative errors are fractions
over nonzero FP64 references. All three exact zeros in attention matched.
ULP32 counts representable binary32 steps from the nearest binary32 value
of the reference. Percentiles use linear interpolation.

| Operator | Absolute | Relative | ULP32 |
|---|---|---|---|
| Attention scalar | 1.63e−8 / 3.82e−8 / 9.31e−8 / 1.20e−7 | 4.65e−7 / 5.38e−7 / 5.66e−7 / 5.99e−7 | 6 / 8 / 9 / 10 |
| Attention grouped | 1.69e−5 / 8.15e−5 / 1.06e−4 / 1.19e−4 | 0.000800 / 0.002748 / 0.003263 / 0.003420 | 9,074 / 30,273 / 32,037 / 32,410 |
| Expert scalar | 1.88e−9 / 1.70e−8 / 2.20e−8 / 3.20e−8 | 4.91e−7 / 9.51e−7 / 1.09e−6 / 1.14e−6 | 5 / 12 / 15.86 / 18 |
| Expert grouped | 8.65e−7 / 2.22e−6 / 2.38e−6 / 2.45e−6 | 0.000115 / 0.01065 / 0.28546 / 1 | 1,510 / 128,971 / 4,168,286 / 904,399,698 |

## Attribution

* **Attention.** All 36 rows below the wide-tile transition matched scalar
  exactly. All 65 rows at widths 16, 17 and 32 matched the scalar value
  rounded to BF16, including the first discrepancy at position 36.
  The output matrix selects one coordinate, so this projection has no
  nontrivial accumulation. The wide dense path rounds its input in
  ifn_dense_round in test/inkling2_small_dense_tc.cuh. Worst absolute error
  occurred at position 41 (0.046630859375 versus 0.0465115116283),
  worst relative at 88 and worst ULP at 97. The scalar absolute maximum
  occurred at position 0, relative and ULP maxima at 14.
* **Expert.** The independent four-plane simulation models E4M3 block
  scales and E2M1 rounding at gains 16, 128, 1,024 and 8,192 on the
  sparse input and repeated activation. Its maximum disagreement with
  the grouped result was 9.14e−10 or two ULP32. This isolates operand
  packing in test/inkling2_small_nvfp4_pack.cuh as the dominant source.
  Ordinary accumulation and activation rounding may contribute to the
  residual. The largest absolute error was at input 128, odd channel
  (0.03010803275 versus 0.03011048564). At input 1, even and odd channels
  rounded to zero instead of 1.152576e−6 and 1.728864e−6. That accounts
  for the 100% relative error and large distance across exponents to zero.
  Scalar maxima occurred at input 126 odd and input 28 even respectively.

## Downstream sensitivity

Added each synthetic output separately to the same captured layer 0
residual. Evaluated the layer 1 MLP RMS normalization and biased sigmoid
router, and independently the final RMS normalization and all 200,058
unembedding rows, in FP64. The linear projections use the exact sparse
or alternating basis of the fixture. The measurements isolate the effect
of the operator delta with downstream arithmetic held fixed.

| Perturbation vs FP64 | Maximum raw router delta | Maximum logit delta | Changed ordered top-eight | Changed greedy token |
|---|---:|---:|---:|---:|
| Attention scalar | 1.06e−8 | 1.55e−7 | 0/101 | 0/101 |
| Attention grouped | 1.05e−5 | 1.54e−4 | 0/101 | 0/101 |
| Expert scalar | 1.57e−7 | 1.98e−6 | 0/129 | 0/129 |
| Expert grouped | 1.34e−5 | 1.56e−4 | 0/129 | 0/129 |

One residual cannot establish stability near decision boundaries. This
is a direct sensitivity probe. It does not roll the perturbation through
the remaining transformer layers. End-to-end generation replay separately
checks consistency with archived outputs within the same numerical profile.

## Reproduction

Use an idle reserved GPU, the pinned Small checkpoint and identity receipt,
and the one_token_prompt.prefill.layer-00.f32 capture with SHA-256
2833a813827f5ab6d6b64d8ef94ca5c3b09238e7619ba623b32df22bb9680651.
Run once per [frame configuration](frame-mix.md).

```sh
OPENBLAS_NUM_THREADS=1 INKLEBERRY_TEST_GUARD_STDERR=1 \
  python3 -B tools/run_cuda_smoke.py "$CUDA_ROOT/lib64" \
  python3 -B test/inkling2_small_fp64.py "$CUDA" "$MODEL" "$VERIFIED" "$RESIDUAL"
```
