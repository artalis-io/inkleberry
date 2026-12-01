# First-projection prepared-operand reference

Use this diagnostic after a completed sparse layer campaign. It extends the
existing test client with `--projection`; production runtime, CUDA kernels,
precision policy and goldens remain unchanged. The capture occurs at visit 0's
first prefill Q/R/G/S hook, before the next projection overwrites shared scratch.
It saves the live packed source, scales if applicable, actual prepared FP16
matrix, first token's FP16 input, all 6,552 outputs and effective cuBLAS alpha.
Raw model-derived buffers stay outside Git.

```sh
make CUDA_ARCH=120a .build/layer-trace
python3 tools/qualify_layers.py \
  --binary "$PWD/.build/layer-trace" \
  --model /external/inkling-model \
  --head-root /external/head-cross-replay/matrix \
  --projection /external/layer-traces/matrix \
  --output /external/new-projection-reference \
  --gpu GPU-APPROVED-UUID \
  --source-revision FULL_COMMIT_SHA
```

Archived sources also require `--source-manifest`. Use the explicitly approved
idle RTX and the same checkpoint/tokenizer as the completed predecessor reports.
The runner retains their exact-prompt, source/model/binary identity, guard,
process supervision, repeated trace and final-state checks. It additionally
requires every entire layer trace to match the predecessor, not merely the final
selected token. Each profile still runs one unobserved request followed by two
observed requests; all captured operator files must match across repetitions.
Do not reuse an incomplete output directory.

## Independent checks

The Python standard-library reference does not call CUDA or reuse its decoder:

- BF16 bits are expanded into IEEE binary32, then `struct` converts to binary16
  with round-to-nearest-even, including signed zeros and subnormal boundaries.
- NVFP4's two E2M1 nibbles per byte are decoded with an explicit 16-value table.
  Each block of 16 uses the independently decoded nonnegative finite E4M3 scale.
  The resulting binary16 bytes must exactly match every device-prepared element.
- The global NVFP4 scale is applied separately, once, as recorded by its binary32
  alpha bits. BF16's effective alpha must be exactly one.
- Every first-token output coordinate is compared with `math.fsum(w*x)*alpha`.
  Binary16 products are exact in binary64; accumulation and final scaling form a
  high-accuracy scalar reference over the actual represented operands.

The existing path calls `cublasGemmEx` with FP16 operands and
`CUBLAS_COMPUTE_32F`. NVIDIA documents its
[compute precision modes](https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t).
See also NVIDIA's [FP4 conversion API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html).
No vendor settings or algorithm selections are changed by this experiment.

Before execution, the diagnostic fixes this conservative per-coordinate sanity
bound for a 2,304-term dot product:

```text
n = K + 2
gamma(n, u) = n*u / (1 - n*u)
bound = abs(alpha) * sum(abs(w*x)) * (gamma(n, 2^-24) + gamma(n, 2^-53))
```

It allows FP32 accumulation/scaling roundoff and the much smaller scalar
reference roundoff. Captured operands must be finite; alpha must be positive and
at least 2^-78, excluding product-scaling underflow for binary16 operands. A
violation fails the campaign and is retained in the report. This is a conservative
sanity guard under the stated arithmetic assumptions, not a universal cuBLAS
accuracy guarantee or a model-quality tolerance. The report also includes actual
RMS, maximum and relative L2 residuals so a loose bound cannot hide their scale.

All four profiles must have byte-identical FP16 inputs before the runner
attributes differences to weights. Holding weights fixed while changing KV
precision must leave this initial operator identical. The cross-profile report
separates the observed output delta into represented-operand reference delta and
remaining arithmetic residual. Changing quantizer decisions is outside this test:
correctly decoding captured packed values does not prove that the quantizer chose
optimal scales or values relative to the original source weights.

CPU tests cover every FP4 code, scale boundaries, BF16 tie/subnormal rounding,
wrong preparation, truncated data, corrupted output, invalid identities, operand
controls and delta decomposition. The model-backed campaign must still pass; CPU
fixtures alone do not qualify GPU arithmetic or whole-model quality.
