# First vision block — private V1 increment

This opt-in experiment implements **layer 0 only** of Inkling-2-Mini's vision
encoder. It is not a public image API or a complete encoder. The remaining 22
blocks, merger/projector and serving integration are still gated.

## Execution boundary

The existing patch-stage owner owns this extension's weights, activations and
host staging. There is one context, stream, cuBLAS handle and retirement path;
exclusive execution remains the existing executor's responsibility. The private
`ifn_vision_block_prepare` validates the complete checkpoint schema, copies the
18 original layer-zero BF16 tensors and prepares a fixed arena. It does not
borrow the mapping after return and performs no allocation per run.

`ifn_vision_block_run` consumes the last successful patch normalization directly
on device. `ifn_vision_block_probe` is an explicit diagnostic alternative using
owned host staging. LayerNorm reuses the unchanged patch-stage implementation.
The new vision-only CUDA file implements biased projections, axial RoPE,
noncausal attention, LayerScale residuals and exact GELU. Decoder kernels,
text goldens, quantization and default serving behavior are unchanged.

Attention uses one head and a bounded query tile at a time; it does not reserve
all heads' quadratic score matrices. The work remains quadratic. The prototype
synchronizes between operations and attention tiles to establish cancellation
and retirement boundaries. It makes no encoder-throughput or responsive-text
scheduling claim. The 64-token probe reservation is not a production image cap.
The full-encoder planner remains a future contract, not this diagnostic arena.

Biased GEMMs accumulate into FP32 scratch, add bias, then round to BF16. Attention
preserves the reference's BF16 score, scaled-score and probability boundaries;
LayerScale rounds its product before residual addition. New CUDA operations are
compiled without fast math or fused contraction. No singleton numerical policy
changes are introduced.

## Qualification

The policy in `test/fixtures/vision-block-policy.json` was committed before GPU
measurement. The offline exporter pins the existing CPU environment, source
files, checkpoint metadata and actual tensor hashes. It supports separately
labelled end-to-end and **matched-operator-inputs** modes. The latter is necessary
to isolate operator arithmetic from accumulated upstream differences; it cannot
substitute for a composed end-to-end encoder claim.

The native client captures 15 boundaries for each of eight reference geometries,
checks repeatability, cancellation recovery, mapping lifetime and native parent
handoff. Independent closed-form probes check noncausal attention, head isolation,
query-tile tails and exact-versus-tanh GELU. The standard-library comparator checks
FP64 original-weight projection sums, derived normalization bounds, exact BF16
residual boundaries, RoPE/GELU budgets and an FP64 attention oracle retaining the
model's BF16 boundaries. CPU tests reject incomplete receipts and wrong oracle
modes; mock-backend tests inject every operation failure and allocation/retirement
failures. Only an executed native report qualifies the CUDA implementation.

```sh
make vision-patch-owner-check vision-block-qualification-check
make CUDA_ARCH=120a .build/vision-block-native .build/abi-probe
# Run only under tools/run_cuda_smoke.py on an approved idle GPU:
# .build/vision-block-native CHECKPOINT.safetensors REFERENCE_DIR NEW_EMPTY_OUTPUT
```

Original model bytes and bulk captures stay outside the repository. See the
[vision design](design/vision-input.md) for the public capability gates.

## Executed RTX qualification — 9 December 2026

Native source revision: `3fd2930` (full identity in the
[scalar report](validation/vision-block-2026-12-09.json)). Device: RTX PRO 6000
Blackwell Max-Q, sm_120a; driver 620.70.10, CUDA 13.5.37. The model revision is
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, pinned Transformers source
`2ee140de2a64a4fcfc9a31a1f8d81422c9343ba7`. CPU reference: Python 3.12.3,
Torch 2.13.0, NumPy 2.3.5, safetensors 0.8.0, CPU-only, eight threads.

| Check | Result |
| --- | --- |
| Real CUDA ABI | 78 prototypes, 9 records, 95 layout checks passed |
| Block lifecycle / closed-form probes | Passed: 8 cases, 120 captures, repeat, cancellation, parent handoff, attention/head isolation, tile tails and GELU |
| Same-input numerical policy | 120/120 passed; maximum relative RMSE 0.000137277, minimum cosine 0.9999999906 |
| Composed CPU-to-block diagnostic | Maximum relative RMSE 0.000605160 across boundaries; output maximum 0.000397082; no full-encoder claim |
| Existing patch stage | 32/32 captures byte-identical to frozen prior native run |
| Existing decoder handoff/text controls | Passed, including four unchanged text golden checks on the same loaded worker |
| Focused Linux ASan/UBSan | Schema, owner faults, cancellation, retirement and sparse checkpoint fixtures passed |
| CUDA Compute Sanitizer | Not run in this reservation; remains a qualification gap |

Exact build commands:

```sh
make -j8 CUDA_ARCH=120a .build/vision-block-native .build/abi-probe \
  .build/vision-patch-native .build/vision-handoff
make -j4 BUILD_DIR=.build-sanitize \
  CFLAGS='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer' \
  LDFLAGS='-fsanitize=address,undefined' vision-patch-owner-check
```

The exporter command uses the documented five path arguments plus explicit
`--native` for paired replay. The native command ran under
`INKLEBERRY_TEST_GPU_UUID=GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`,
`INKLEBERRY_TEST_TIMEOUT_SECONDS=900`, `timeout -k 30 960` and
`python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64`. The comparator command:

```sh
python3 tools/compare_vision_block.py --native ../native-01 \
  --reference ../paired-reference-01 --output ../paired-comparison-01.json
```

Full launch commands, original receipts, binary/source hashes, policy hash, raw
vectors and logs are retained at
`core:/data/scratch/ifn-vision-block-one-20261209/` and scalar/controller evidence
at `~/artalis.io/data/ifn-vision-block-one-20261209/`. No model data is packaged.
The vLLM queue was checked empty; stop/start used hsctl with restoration in
`finally`. Application configuration and gateway state were not changed.

Next gate: review this block, run CUDA memory checking and larger geometries,
then extend the qualified path to all 23 blocks and the merger/projector. Keep
public vision serving disabled until composed features, decoder behavior,
latency/cancellation and request isolation pass their own gates.

Host `check install-check install-contract-check`, clang-format 18 lint, generated
checks and deterministic extracted-release checks passed on macOS. Modular and
amalgamated Linux fuzz smoke targets passed 3000 runs each using the installed
`SAN_CC='clang --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13'`. Initial fuzz
attempts were not passes: system macOS Clang lacked libFuzzer; Linux Clang's
default GCC 14 selection lacked the libstdc++ linker file. No host dependency was
installed or modified. The focused Linux ASan/UBSan result is not a full sanitizer
suite claim.

Restoration completed at **2026-12-09 22:04:32 UTC**: HTTP 200 on port 8086,
active/running service, `NRestarts=0`, original 87,286/87,310 MiB GPU allocations.
The restoration receipt checksum is retained in the scalar report. The expanded
cancellation-at-every-poll test also passed under Linux ASan/UBSan.

The [larger-geometry and CUDA safety follow-up](vision-block-scale.md) records the
subsequent qualification; historical pending items above describe that earlier run.
