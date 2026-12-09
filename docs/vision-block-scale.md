# First vision block: CUDA safety and larger geometries

This qualification extends the private first-block experiment. It does not change
runtime, decoder, quantization, CUDA mathematics, public ABI or serving defaults.

## Reproducible probes

`test/vision_block_scale.c` invokes the same prepared private owner as the small
block test. Synthetic BF16 activations use a fixed integer recipe, checked again
independently by the CPU grader. They are **not images or encoder features from a
customer workload**. All weights come from the original checkpoint; the shared
CPU reference loader verifies the pinned sources, environment and original tensor
hashes. Its extraction was regression-tested against all 231 previous binary
reference vectors, byte-for-byte.

The frozen policy is `test/fixtures/vision-block-scale.json`: grids 8×8, 16×16,
32×32 and 32×64, query tiles of 64, one warmup, five measured repetitions and the
unchanged first-block aggregate error budget. The maximum is 2048 image-token
equivalents / 8193 encoder positions, not an approved shipping input cap.

Each ordinary run measures synchronous block-call duration, including host input
validation/staging and device copy. It excludes preparation, weight upload and
snapshot export. These are host wall-clock measurements, not CUDA-event kernel
latencies or end-to-end image TTFT. Five output hashes must match the warmup;
a cancelled result must be hidden; recovery on the same owner must reproduce the
original output; destruction must succeed before the receipt is written.

The 1 ms cancellation deadline is armed by a test-only backend observer when the
first real attention operation begins. It is not spent validating/copying input.
The report records deadline overrun and maximum polling gap. Calls are cooperative;
this is not GPU preemption or a latency SLA. The prototype has no HTTP scheduler,
so queued text-request latency is not measured here.

The CPU grader computes the complete pinned reference first-block output for each
synthetic input and checks all output elements via aggregate RMSE/cosine. Small
operator-level qualification remains a separate gate; no full-encoder claim is
inferred from either report. Receipt tests reject wrong geometry, truncated or
nonfinite/tampered data, altered input identity, incomplete cancellation and
inconsistent timing/repetition metadata.

```sh
make vision-block-scale-check .build/vision-block-scale.o
make CUDA_ARCH=120a .build/vision-block-scale .build/vision-block-native
# Guarded, approved idle RTX only; output directory must be new and empty:
INKLEBERRY_TEST_GPU_UUID=GPU-... INKLEBERRY_TEST_TIMEOUT_SECONDS=1800 \
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  .build/vision-block-scale /external/checkpoint.safetensors 32 64 64 5 /external/new-output
```

CUDA memory tools must use the matching toolkit's explicit path. On the qualified
host `/usr/bin/compute-sanitizer` is version 2022.4.1 and failed to locate its
injection library before running any kernel. The CUDA 13.5 installation contains
Compute Sanitizer 2026.4.0.0 at
`/usr/local/cuda-13.5/compute-sanitizer/compute-sanitizer`. No package, driver or
system configuration changes are required or performed.

Native raw artifacts remain outside the repository. Scalar results, exact source
and toolchain identities, commands and restoration evidence accompany this report.
Full 23-layer/projector execution, real images, queued-text latency and an input
cap remain subsequent qualification gates.

## Executed RTX results — 9 December 2026

Source `1b7d94f1dd2ce430bedcec3356845a778d27d0af`, RTX PRO 6000 Blackwell Max-Q, sm_120a, CUDA 13.5.37, driver 620.70.10. The checkpoint/reference revisions and environment are the same as the [first-block report](vision-block.md).

| Grid | Positions | Median ms | Min–max ms | Cancellation overrun µs | Relative RMSE | Sampled VRAM MiB | Host peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8 | 257 | 1.468 | 1.417–1.529 | 7.0 | 0.000669 | 562 | 813.4 |
| 16×16 | 1025 | 5.013 | 4.970–5.048 | 15.8 | 0.001777 | 562 | 816.3 |
| 32×32 | 4097 | 21.109 | 20.860–21.233 | 5.7 | 0.001679 | 948 | 818.2 |
| 32×64 | 8193 | 49.594 | 49.183–50.502 | 16.6 | 0.001653 | 1234 | 846.9 |

All four composed CPU comparisons passed the frozen policy; repeats and recovery
were exact. VRAM is the maximum sampled whole-device allocation at 0.5 s intervals
on the reserved device and may miss transient peaks. Host RSS is `/usr/bin/time
-v`'s process high-water mark, including mapping/runtime overhead. Instrumented
runs are excluded from the timing table.

CUDA 13.5 Compute Sanitizer 2026.4.0.0 reported:

- Small eight-case suite: memcheck **0 errors, 0 leaked allocations/bytes**;
  initcheck **0 errors**; racecheck **0 errors, 0 warnings, 0 hazards**.
- Largest 8193-position case: memcheck **0 errors, 0 leaked allocations/bytes**;
  one measured repetition under instrumentation, not a performance result.
- The unchanged decoder/text control also passed its four golden checks.

The initial failed PATH-launcher attempt and its restoration are retained. The
successful retry uses a separate output subtree and the full toolkit path. Neither
attempt installed anything or changed service configuration. Stops/starts used
hsctl with queue checks and finally restoration.

Full command arguments, UUID guard, source/binary hashes, resource records and
raw arrays remain at `core:/data/scratch/ifn-vision-scale-20261209/`; controller
and scalar evidence is copied to `~/artalis.io/data/ifn-vision-scale-20261209/`.
The successful run is under `retry-02/`; the prior attempt is not a pass.
The [machine-readable report](validation/vision-block-scale-2026-12-09.json)
retains all five samples, policy, environment and evidence hashes.

Both reservations restored vLLM successfully. Final restoration completed at
**2026-12-09 22:27:46 UTC**: HTTP 200 on port 8086, active/running,
`NRestarts=0`, original 87,286/87,310 MiB GPU allocations. Gateway configuration
was unchanged. Host/install/contract checks, lint and deterministic extracted
source/embedding/runtime archive checks passed. After the separately merged
serving-readiness baseline advanced, focused serving regressions passed again;
GitHub CI reruns on the refreshed branch. No merge gate was bypassed.
