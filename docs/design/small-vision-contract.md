# Inkling 2 Small vision reference (S-V0)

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
The next step is comparison against a separately implemented native Small
encoder. CPU repeatability cannot qualify CUDA arithmetic, memory use,
decoder handoff, output quality or throughput.
