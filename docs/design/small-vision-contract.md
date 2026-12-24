# Inkling 2 Small vision reference and standalone encoder (S-V0 through S-V2)

Small remains a text-only provider. This CPU qualification tool reads the
original checkpoint and writes evidence outside the checkout. It never loads
a text model, creates a GPU session or changes serving capabilities.

## Inventory evidence

On 24 December 2026 the native C binder accepted the original header of
shard 24 under the 4608-wide schema. The index and config matched the
[Small pins](../../tools/inkling2_small_reference.json) for revision
`885d78bfca61a7e9a498e33cfa7ad35850533b8c`. All 422 visual roles are in
that shard. They total 655,386,624 BF16 bytes. The two projector matrices
have shapes [4096, 4096] and [4608, 4096]. A Mini output projector and a
same-size transposed Small projector both fail binding. The metadata test
used a sparse file with the real header and original length. It establishes
the mapping contract only. Payload integrity and reference activations
require the full capture below.

The Small processor metadata has SHA-256
`b326f9a5d49c037c463045bec4d80229f5463048df7d6de95b597667888228ae`.
Its parsed JSON equals the pinned Mini processor configuration, including
the placeholder, 40-pixel cells, rescaling and normalization. Their raw
digests differ. Six frozen strided RGB/RGBA processor cases matched the C
preprocessor in FP32 and the independent BF16 conversion test. No Mini
encoder or projector output serves as a Small activation golden.

## Reproduction

Run `make -j4 vision-input-check vision-model-check` for the CPU tests with
no checkpoint. They include sparse fixtures, cross-width rejection, visual
shard assignment, overlapping ranges and activation dimensions.

For metadata-only validation, supply the pinned config.json,
processor_config.json and model.safetensors.index.json under CHECKPOINT.
HEADER contains the first 56,312 bytes of model-00024-of-00024.safetensors
including the eight-byte length. Choose a new external output directory.

```sh
python3 -B tools/small_vision_reference.py --checkpoint "$CHECKPOINT" \
  --header-only "$HEADER" --model-program .build/vision-model --output "$OUT"
```

For the full capture, supply the unmodified shard, the exact offline
[vision reference source](vision-reference.json), the
[frozen CPU environment](../../test/fixtures/vision-v0.json), and the
public logo pinned by the [FP32 policy](../../test/fixtures/vision-encoder-fp32-policy.json).
Use the vision source revision 2ee140de, independently of the text oracle.
The script checks the entire shard digest before opening weights. Other
text shards are outside this check.

```sh
python3 -B tools/small_vision_reference.py --checkpoint "$CHECKPOINT" \
  --transformers-source "$TRANSFORMERS_SOURCE" --logo "$LOGO" \
  --model-program .build/vision-model --pixels-program .build/vision-pixels \
  --output "$OUT"
```

Only a completed receipt with `shard_verified` true and seven case records
is CPU activation evidence. Each case must match the pinned processor and
repeat all 28 FP32 stages bit-for-bit. Stage 0 is pre-layer normalization,
1–23 are block outputs, 24 is the merged patch view, 25 and 26 bracket the
activation and 27 is the final projected matrix. Files are contiguous
little-endian FP32. Retain the receipt and bulk tensors outside the repository.
## Standalone FP32 comparison (S-V1)

The private encoder reuses the 23 vision blocks and the 4096-wide GELU
intermediate. It validates the full tensor inventory before upload and
selects a 4608-wide final projection only for the Small FP32 path. Its
512-cell limit covers this corpus only. Mini keeps its own width, profiles
and limits. A Small owner cannot attach to the Mini decoder.

Build with `make -j6 CUDA_ARCH=120a cuda-abi-check .build/vision-encoder-native`
and keep the same immutable checkpoint used for the full S-V0 export.
Reserve both GPUs exclusively for the entire run. Check both UUIDs and
services before and after the run, including on failure. Set `GPU0` and
`GPU1` to the approved UUIDs and `NATIVE` to a fresh external directory.
The standalone encoder executes on GPU0. Run the following inside the
reservation after verifying the S-V0 receipt.

```sh
set -eu
shard="$CHECKPOINT/model-00024-of-00024.safetensors"
echo "ed5f05298ba5605db2cb957866d08024fa708de8c0d45e7268e4f7da9b58dfed  $shard" | sha256sum -c -
for uuid in "$GPU0" "$GPU1"; do
  INKLEBERRY_TEST_GPU_UUID="$uuid" python3 -B tools/run_cuda_smoke.py "$CUDA_ROOT/lib64" /bin/true
done
mkdir "$NATIVE"
INKLEBERRY_TEST_GPU_UUID="$GPU0" python3 -B tools/run_cuda_smoke.py "$CUDA_ROOT/lib64" \
  .build/vision-encoder-native "$shard" "$OUT" "$NATIVE" --small
```

Compare offline with NumPy from the CPU reference environment.

```sh
python3 -B tools/small_vision_native.py --checkpoint "$CHECKPOINT" \
  --model-program .build/vision-model --reference "$OUT" --native "$NATIVE" \
  --output "$NATIVE/report.json"
```

### Evidence from 24 December 2026

On rtx-85b4 the full S-V0 export at `c5851fe` verified shard 24 and
repeated every stage exactly. The standalone build at `fa4b5db` used an
RTX PRO 6000 Blackwell Max-Q, CUDA 13.5.37, driver 620.70.10, SM120a,
tile 64 and FP32 pedantic GEMM. All 422 weight hashes and seven canonical
inputs matched. All seven cases passed five exact feature repeats,
cancellation, shape recovery and cleanup. Both devices returned to their
initial memory levels with no compute processes and unchanged services.

The comparison at `5b9c270` measured 196 stage pairs. The largest relative
row RMSE across all stages was 0.000130046 at block 23 on the logo.
Across the 527 projected rows the worst relative RMSE was 0.000041852
and the minimum cosine was 0.99999999917. All seven final matrices passed
the existing Mini FP32 diagnostic limits of 0.01 and 0.99995. Intermediate
stages are reported individually without a pass threshold.

| External evidence | SHA-256 |
| --- | --- |
| CPU receipt | `5c3776e0674de30641c673550e7c2721a9d4810e305bf90457f13247571a35b1` |
| Native receipt | `971a63549ff17718714e9f515e6eede1a3d904bdd06a5a206d9fb7ac53db7f92` |
| Comparison | `97ed218d9ae9acec613d512ad035bccbdcbec1f08b963b65e33b9521f96b1942` |

This screen establishes standalone agreement on the recorded inputs only.
## Private singleton decoder handoff (S-V2)

The source-only `vision` qualification build enables `IFN_SMALL_VISION_PROBE`.
It prepares the S-V1 encoder on GPU 0 from the Small worker's immutable
shard 24 mapping. The worker checks its existing two-device memory plan
against free space **after** the encoder loads. This standalone test
requires extra encoder and fixture memory outside the text pilot budget.
Provider capabilities, batch scheduling, HTTP and the installed ABI stay
unchanged.

The caller holds the execution lease and supplies a fresh singleton lane,
one canonical image of at most 512 cells and an exact span of token 200054.
The adapter validates the full prompt before encoding. It stages projected
FP32 rows in one allocator-owned attachment and rounds once to BF16 with
ties to even. After text embedding normalization it copies each row to the
corresponding 4608-wide host frame before layer zero. It preserves text rows
and depth history. The synchronous copy leaves no DMA reference to the
attachment. The prefill clears the hook on return, including cancellation.
Ordinary decode uses the resulting history. Poisoned owners require teardown.

Run `make small-admission-check` for the CPU placement and rejection tests.
The native procedure below requires the same S-V0 Python environment with
the pinned Transformers source on PYTHONPATH, full S-V0 and S-V1 captures,
an immutable Small checkpoint, CUDA 13.5 and a reserved pair of idle SM120a
devices on the pilot host. Use fresh external directories for BIN and WORK.
Set MODEL, GPU0, GPU1 and GPU_LOCK to the checkpoint directory, the two
approved UUIDs and the shared lab lock path. The guarded launcher checks
each UUID separately and records both devices and services at teardown.

```sh
export CUDA_VISIBLE_DEVICES="" CUDA_ROOT=/usr/local/cuda-13.5
export GPU0 GPU1 GPU_LOCK MODEL
bash test/small_persistent/build.sh "$BIN" vision
make .build/vision-model
python3 -B test/small_persistent/vision.py prepare --checkpoint "$MODEL" \
  --model-program .build/vision-model --reference "$OUT" --native "$NATIVE" --work "$WORK"
bash test/small_persistent/qualify-vision.sh "$BIN" "$WORK"
python3 -B test/small_persistent/vision.py score --checkpoint "$MODEL" --work "$WORK"
```

The same-input gate requires exact hashes of all embedding and first-layer
rows, exact final norm hashes and bitwise equality of all 200,058 logits at
prefill and four teacher-forced steps. Compare live encoding with independent
PyTorch rounding and direct replay of the S-V1 rows for a four-cell interior
span, a span crossing position 2048 at the prompt tail and a 512-cell logo.
Check cancellation during encoding, prefill and decode, then require exact
text replay on the same worker. CPU-reference features have a separate
logit sensitivity report. The three template-based logo questions use the
existing name, hat and water keyword probes with EOS within 96 tokens.
Inspect the actual answers. Timings include diagnostic work and cannot
establish a throughput or latency regression bound.

Native S-V2 results, end-to-end quality, matched speed, serving and larger
images remain unqualified.
