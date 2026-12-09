# Vision patch stage — private V1 increment

This increment implements the first native encoder stage and its resource owner:
canonical pixels → BF16 native patches → cuBLAS projection → position/class
addition → biased LayerNorm. It does not implement any of the 23 vision blocks,
the merger/projector, public image ABI, codecs or HTTP image serving.

## Architecture and ownership

`src/engine/engine_vision_patch.c` is a private C owner using the existing injected
GPU memory/context/stream/copy backend. The native adapter composes that backend
with the existing checked cuBLAS handle lifecycle and the new vision stage bridge.
Scheduling, HTTP, decoding and quantization policy do not enter this owner.
Exclusive execution is a caller obligation; this is not a second GPU scheduler.
The eventual decoder integration must invoke it under the existing executor lock.

Creation allocates bookkeeping and bounded host input staging through the injected
allocator. Preparation validates all 422 vision roles, then copies only the six
roles needed by this stage into owned host/device storage. The mapping is not
borrowed after preparation returns, including on failure. No encoder quantization
or decoder weight-conversion recipe is applied. Device allocations are fixed at
preparation; runs allocate nothing. The capacity of 64 image tokens in the probe
is a test reservation, not a shipping image cap.

Host staging remains owned until physical retirement, including after failed
asynchronous copy or synchronization. D2H snapshots also use staging, so failed
copies cannot leave writes pending into released caller memory. Synchronization
failure prevents cleanup frees; failed free/BLAS/stream/context cleanup retains
the handle for retry. Backend errors poison execution; cancellation does not.
No device reset, default-stream ownership or detached work is introduced.

The private run interface checks geometry/counts/nonfinite input. It polls
cancellation before work, between synchronized operators and after completion.
This does not preempt a cuBLAS or CUDA call. Cancelled or failed runs do not expose
snapshots. The native test closes the original mapping before executing any case,
exercises cancellation after packing and verifies exact repeat results afterward.

## Numerical boundary

New operations live in `cuda/vision_patch.cu`, separate from retained text kernels.
They compile without fast math and with `--fmad=false`. Patch packing casts the
qualified FP32 preprocessing output to BF16 and preserves 2×2 block order. The
bias-free projection uses original BF16 weights and inputs, FP32 cuBLAS
accumulation and BF16 output. Bilinear positions use the pinned half-pixel/border
rules and explicit reference cast points. The class token precedes all patches.
LayerNorm uses FP32 mean/centered variance, epsilon 1e-5, BF16 weights/biases and
BF16 output. Text RMSNorm is not reused as a substitute.

The internal CUDA schema adds one record/operator. Independent CUDA-side layout
and the generated C representation are compiled together: 77 prototypes, eight
records, 87 layout checks. Original upstream ABI payload hashes remain frozen;
the additive vision entry does not refresh or weaken their baseline.

## Executed qualification — RTX, 9 December 2026

The detailed [result](validation/vision-patch-2026-12-09.json) distinguishes native
execution, same-input operator checks and composed end-to-end comparison.

- Native source `7914f7002d9bf9490116ee07c7176b5e89cdd624`; RTX PRO 6000 Blackwell
  Max-Q, `sm_120a`, CUDA 13.5.37, driver 620.70.10. No text kernel/golden changes.
- Eight synthetic RGB/RGBA cases: 1×1, 40×40, 41×41, 41×39, 9×9, 81×41, 641×41
  and 41×641. Includes transparency, padding, noncontiguous source rows and
  interpolation borders. All 32 native captures repeated exactly, cancellation
  recovery passed and the owner closed successfully.
- The CPU oracle verifies pinned source/config hashes and all six weight hashes
  against the frozen V0 inventory. Original weights remain external.
- **32/32 same-input operator checks passed** under the predeclared policy.
  Packing and position/class addition are bit-exact. Projection maximum relative
  RMSE is 0.000057698, with zero independent FP64-dot bound violations.
  LayerNorm maximum relative RMSE is 0.000003936.
- **Composed end-to-end qualification remains failed.** Three captures exceed
  the element-wise limit: one wide-image embedding element and 12 normalized
  elements across the wide/tall cases. All aggregate relative-RMSE limits pass.
  No tolerance was changed and no new golden was created.

The first failed element is wide-image patch 33/channel 181. Its FP64 dot is
−0.016418514598626643, close to the BF16 midpoint −0.01641845703125. GPU/CPU
projections round to −0.016357421875/−0.0164794921875. Both satisfy the declared
FP32 accumulation plus BF16 rounding bound. Position addition partially cancels
this value; the final embedding differs by 0.0001220703125, exceeding two ULPs at
that smaller magnitude. Replaying position addition with the identical captured
projection is bit-exact, separating local position arithmetic from propagated
rounding. This is not a waiver of the composed gate or a full-encoder quality claim.

Same-input replay is explicit and hash-bound. The grader rejects use of its
reference in an ordinary end-to-end comparison and marks its successful report
`end_to_end_qualified: false`. Native work is not rerun or altered by CPU replay.
Further numerical-contract review is required before advancing to vision blocks.

Host, installed C/C++, installation-contract, lint, six grader regressions and
focused Linux ASan/UBSan ownership/sparse-fixture checks passed. Fault schedules
cover host/device allocation, preparation, each operator, cancellation/recovery,
poisoning and retry after failed sync/free/BLAS/stream/context cleanup. These are
mock backend faults, not injected GPU hardware faults. Reference-free and extracted source/runtime/C/C++ package checks passed. The text-golden handoff command was **not run** in the
reservation: the preceding comparison failed closed. No fresh native text
performance, compute-sanitizer, GB10/Ampere or full vision task result is claimed.

## Reproduction

Use a new empty native directory and new reference directories. Do not execute
beside other workloads or bypass the existing reserved-GPU guard.

```sh
make -j8 CUDA_ARCH=120a .build/vision-patch-native .build/abi-probe
make vision-patch-owner-check vision-patch-grader-check
INKLEBERRY_TEST_GPU_UUID="$RESERVED_RTX_UUID" \
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  .build/vision-patch-native /external/model.safetensors /external/new-native
```

The optional CPU exporter takes `--transformers-source`, `--checkpoint`, `--v0`
and `--output`. Default mode exports a composed reference. Only explicit
`--native-operands /external/new-native` creates a same-input diagnostic reference.
The comparator similarly requires explicit `--matched-operator-inputs` for that
mode. The policy is `test/fixtures/vision-patch-policy.json`, checked in before
native execution; operators must not tune it after a failure.

Raw vectors, reference tensors, commands, binary hashes and logs remain at
`core:/data/scratch/ifn-vision-patch-stage-20261209/` and
`~/artalis.io/data/ifn-vision-patch-stage-20261209/`. No application rollout occurred.

## Service restoration

The existing vLLM queue was empty before the authorized pause. Stop and start
both used hsctl, with restoration in `finally` after the failed comparison.
The cold startup completed at 18:55:52 UTC: HTTP 200 readiness, original
87,286/87,310 MiB GPU allocations, active/running service and zero unexpected
restarts were verified. Gateway/service configuration was unchanged. The overall
qualification command's exit 1 denotes the failed numerical comparison, not a
failed native probe or failed restoration.

A subsequent [candidate composition contract](vision-composed-contract.md)
checks the same unchanged captures with derived FP32 bounds and exact addition
boundaries. It preserves this report's failed pointwise verdict and requires
review before adoption; no encoder or serving capability is enabled.
