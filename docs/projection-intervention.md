# First-Q/R/G/S precision intervention

This diagnostic asks whether replacing the first physical layer's Q/R/G/S
projection materially changes the frozen 8K native/HF code discrepancy. It is not
a production precision mode. Runtime files, CUDA kernels, defaults, dependencies
and goldens remain unchanged.

## Isolation

The existing test-only numerical taps replace the Q/R/G/S **output**, after the
ordinary calculation and before its consumer. Live model descriptors never
change: changing their kind would also change the fused key/value/input path.
Only visit 0 is targeted, in every prefill chunk and recorded forward/decode path.
Other physical layers and operations keep their original profile. Graphs stay
enabled; MTP stays off; FP8 KV, 65,536 context capacity, greedy sampling and the
1,536-token output budget match the completed precision controls.

Both replacement variants use the checked existing cuBLAS FP16-input GEMM and
ordinary preparation scratch. The BF16-input `linear_h` bridge does not implement
BF16 weights, so it must not be used as if it did. Using cuBLAS at decode changes
this operator's reduction/dispatch path. A separate NVFP4 replay control measures
that confound, retaining the same weights and FP16 input. This is a targeted
weight-and-execution experiment, not proof of pure representation causality.

| Variant | Model profile | First Q/R/G/S operation |
| --- | --- | --- |
| Baseline | NVFP4 | Unchanged; taps do nothing |
| Exact control | Source-preserving dense BF16 | Unchanged; taps do nothing |
| NVFP4 replay | NVFP4 | Existing cuBLAS replay with original NVFP4 weights |
| BF16 intervention | NVFP4 | Same cuBLAS replay with original BF16 operands |

`exact` retains the checkpoint's mixed-format experts; it is not all-BF16 or
mathematically exact. No-op controls must reproduce the frozen precision-control
output tokens and finish reasons before intervention results are interpreted.

Each variant runs the existing two fresh-cache generations for both code and
prose. Observed head replay must preserve the entire unobserved output, including
its first HF divergence and finish reason. The fixed code task is compiled and
executed against its original numeric harness. Failed task checks are reported;
collection completion is not a quality pass.

Hook counters count **host invocations**, including graph recording. They are not
counts of graph replays or per-token operator executions. The recorded graph
contains the selected replacement. A graph/capture error fails the run; the tool
must not silently disable graphs to get a result. Diagnostic timings are not
production throughput measurements.

## Reproduction

Use the approved idle RTX after the persistent-worker endurance qualification
has finished successfully. Do not interrupt it or compete with it. Keep model
buffers and full reports outside Git.

```sh
make -j2 CUDA_ARCH=120a .build/projection-intervention
make projection-intervention-check
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
PYTHONPATH=/external/pinned-transformers/src \
/existing/reference-env/bin/python tools/qualify_projection_intervention.py \
  --binary "$PWD/.build/projection-intervention" \
  --operands /external/projection-reference/matrix/state-2/projection-1.source.bin \
  --controls /external/precision-controls/matrix/report.json \
  --reference-root /external/completed-hf-reference/reference \
  --model /external/inkling-model --gpu GPU-APPROVED-UUID \
  --source-revision FULL_COMMIT_SHA --output /external/new-projection-intervention
```

An attested source archive additionally needs `--source-manifest`. The controller
reuses existing source verification, owned process supervision, GPU admission,
reference selection, receipt validation, first-divergence logit comparison and
code harness. Original operand hashes must match the completed
[quantization audit](validation/rtx-quantization-diagnosis-2026-12-01.json).
Model, binary, reference, operand, input and source hashes are checked before and
after. A missing/mismatched control, incomplete receipt or changed identity stops
collection. Output directories must be new.

Interpret BF16 versus NVFP4 **replay** first, then compare both against the frozen
baseline and dense BF16 control. A plausible new response alone does not close
numerical fidelity, and failure to recover HF does not prove this operator is
irrelevant. Do not change defaults or goldens on the basis of this one experiment.

CPU stubs verify target selection, disabled/no-op behavior, prefill/forward
buffer isolation, model descriptor preservation and backend-error propagation.
Python fixtures reject changed controls, missing coverage and false identities.
Native CUDA build, graph execution and resulting task quality still require the
model-backed run; host tests cannot establish them.

An explicitly approved second GPU may run this experiment concurrently using
`--gpu SECOND_UUID --reference-gpu ORIGINAL_UUID`. Both identities are retained
in the receipt. This does not rewrite the frozen reference or relax token/finish
matching: fresh no-op controls on the second device must reproduce the frozen
sequences before intervention is admitted. Report concurrent host/GPU workloads;
such a run cannot qualify isolated performance or replace the endurance result.

The [second-RTX receipt](validation/rtx-second-gpu-projection-2026-12-02.md)
records successful native execution of the four variants, including recovery of
the complete frozen HF code sequence by the targeted BF16 replacement.
