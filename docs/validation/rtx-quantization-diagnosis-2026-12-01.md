# RTX first-projection quantization diagnosis — 1 December 2026

The first Q/R/G/S weight-profile discrepancy is explained by the represented
NVFP4 weights. This offline extension found **no packing-policy mismatch** in
that operator. It does not close the whole-model 8K native-versus-HF discrepancy.

[Machine-readable receipt](rtx-quantization-diagnosis-2026-12-01.json) ·
[Reproduction and definitions](../quantization-diagnosis.md) ·
[Predecessor arithmetic check](rtx-projection-reference-2026-12-01.md)

Executed on the controller using Python's standard library and frozen operands
captured on the approved RTX PRO 6000. No GPU work, inference rebuild, kernel,
precision-default, golden, dependency or serving changes were made. Read-only
checkpoint extraction on `core` confirmed the four original BF16 tensors match
the captured BF16 source byte-for-byte. The existing endurance run was not stopped.

| Check / measurement | Result |
| --- | ---: |
| Source elements inspected | 15,095,808 |
| Original BF16 concatenation matches capture | Yes |
| Global scale equals BF16 amax rule | Yes |
| E4M3 scale policy mismatches / blocks | 0 / 943,488 |
| FP4 rounding policy mismatches / elements | 0 / 15,095,808 |
| FP4 midpoint ties (current policy rounds away from zero) | 25,435 (0.1685%) |
| Source values above rounded block's represented range | 518,207 (3.4328%) |
| Nonzero source values represented as zero | 1,043,708 (6.9139%) |
| Weight relative L2 error against source BF16 | 9.49396% |
| Weight RMS / maximum absolute error | 0.00197790 / 0.02287946 |
| First-token projected weight-delta RMS | 0.08541752985 |
| Predecessor observed GPU output-delta RMS | 0.08541732839 |

The last two quantities agree at the scale already established by the independent
GEMM reference. The predecessor measured the arithmetic-delta residual as only
0.001299% of the observed cross-profile delta's L2 norm. There is no evidence here
of a large first-projection GEMM error.

| Component | Rows | Weight relative L2 error | First-token output-delta RMS |
| --- | ---: | ---: | ---: |
| Query | 3,072 | 9.49918% | 0.08123210 |
| Relation | 384 | 9.47392% | 0.09247042 |
| Gate | 3,072 | 9.49208% | 0.08810214 |
| Sink | 24 | 9.38705% | 0.12990647 |

Weight error is similarly sized across all four components; this is not evidence
of one corrupted concatenation segment. Rounding block scales down can leave
some source values outside the represented block range. Both that loss and the
midpoint policy merit controlled experiments, but neither count alone proves a
bug or justifies changing production numerics.

The earlier traces already show different expert selection at the next visit and
substantial later-vector divergence. They establish propagation, not a causal
explanation of the failed generated code. BF16 dense mode recovering the frozen
625-token HF answer remains a separate diagnostic control, not a proposal to
change defaults; the existing precision trade-off cohort is also still mixed.

Executed checks: six new synthetic tests plus the existing precision/head/layer/
prepared-reference suites (28 tests total); model-derived CPU audit across every
weight and block above. No new GPU generation, cross-device qualification,
whole-model quantizer audit or alternative-rounding quality experiment was run.
Those remain separate from this operator-level result.

`make precision-probe-check` and `make release-check` passed, including the
extracted source package, C/C++ embedding and runtime archives. The final CPU
rerun reproduced every reported count and metric exactly.
