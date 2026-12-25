# Inkling 2 Small vision from reference to HTTP (S-V0 through S-V6)

The Small throughput and interactive profiles remain text-only. The
[vision profile](#s-v3-singleton-provider) enables the singleton C ABI
and [HTTP serving](#s-v4-singleton-http). For later diagnostic results
see the [S-V8 decision](small-vision-retention.md#s-v8-result).

The S-V0 CPU qualification tool reads the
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

The source-only `vision` qualification build enables `IFN_SMALL_VISION`.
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

### S-V2 evidence from 25 December 2026

Commit `962af58` ran on rtx-85b4 with two RTX PRO 6000 Blackwell Max-Q
GPUs, SM120a, CUDA 13.5.37, driver 620.70.10, GCC 13.3 and six OpenMP
threads. The test used the persistent single-lane Small pilot profile,
original 24 shards, FP32 vision on device 0, tile 64 and BF16-rounded
features. All seven S-V1 inputs passed revalidation before the run.

**Same-input replay passed 3/3.** All embedding and first-layer row hashes,
final norm hashes and 15 complete logit vectors matched the external
S-V1 native replay bit-for-bit. Encoding cancellation and layer-24
interruptions in image prefill and subsequent decode all recovered. Six
text tokens plus four forced decode steps produced identical states and
logits before and after the image trials on the same worker.

**CPU-feature sensitivity remains visible.** After rounding, 20 of 18,432
square elements and 7,672 of 2,359,296 logo elements differed between the
CPU and native encoder. Feeding those different rows to the same Small
decoder preserved all 15 greedy heads in these probes. Logit drift was
substantial in the longer prompts. RMSE below covers all five vectors of
200,058 post-softcap logits per prompt.

| Prompt rows | Image span, zero-based | Matching heads | Logit RMSE | Maximum absolute difference |
| --- | --- | --- | --- | --- |
| 6 | 1–4 | 5/5 | 0.000298 | 0.002655 |
| 2051 | 2047–2050 | 5/5 | 0.410079 | 3.011284 |
| 514 | 1–512 | 5/5 | 0.466308 | 2.715624 |

**Logo questions passed 3/3.** The pinned Small template produced
“Inkleberry Finn”, “A straw hat.” and “The character is on water.” All
three responses reached EOS in 8, 8 and 10 tokens respectively. The
single-run encoder plus prefill times were 6.184, 5.928 and 6.026 seconds.
No matched speed baseline was collected. The probes do not establish
broader task quality, CPU logit parity, multi-image support, serving
readiness or larger-image behavior.

Both UUID guards passed before and after execution. Memory returned to 2
and 26 MiB with no compute processes, and all four service states matched.
External evidence is under `/data/scratch/ifn-sv2.rXUsjEB9/work` on rtx-85b4.

| Artifact | SHA-256 |
| --- | --- |
| Qualification executable | `5bd6a424ef53f5bbfc9d41ab14a51c294a9edbfe75f06a2603b1a42efc40c8d6` |
| Input manifest | `ad619e583bad9cd46b158c6c95d8de22d9959255f2e8a9268a6661c8d2db2c71` |
| Run log | `33a613b7a20574c6f7dc43097f82609d494c44bb8de0f3db99289a16db125354` |
| Sensitivity and answers | `7a85a4f7c426268e54817e8518a46ac18f9078cc943230a8a73c4632fcefc124` |

## S-V3 singleton provider

Build the source-only Linux SM120a profile in fresh external directories.
Use the same CUDA toolchain and checkpoint as S-V2. Keep the four shared
libraries together and use the headers from that installation.

```sh
bash experimental/small/build.sh "$BIN" "$PREFIX" vision
```

The [installed client](../../test/small_persistent/vision_provider.c)
illustrates the complete lifecycle. The public ABI layout and backend ID
remain unchanged. The singleton profile exposes extension 8 version 1 and
omits the paired batch and refill extensions. Leave the model extension
empty for text-only execution. The throughput and interactive builds
continue to expose their existing batch and refill APIs without vision.

1. Query `IFN_INFER_EXT_VISION_API` and initialize the model options with
   its defaults. Use the returned `small-vision-native-fp32-v1` profile and
   the pinned config, processor and template digests. Supply extension
   `IFN_INFER_EXT_VISION_MODEL` version 1 at model creation. Choose one
   image and a maximum of 1–512 cells. The loader verifies all 24 shards,
   tokenizer, metadata and visual tensor roles. Image-enabled model
   fingerprints incorporate the processor digest and numerical profile.
2. Check the session plan and prepare under exclusive reservation of both
   devices. The plan adds FP32 encoder weights and workspace to device 0
   and host staging to the Small pilot budget. The encoder reads the
   existing shard 24 mapping. Session close drains both devices and
   releases the encoder and worker. Retain the session on cleanup failure.
3. Check session capabilities after preparation. Send raw token IDs with
   one exact span of token 200054 and extension `IFN_INFER_EXT_IMAGE_INPUT`
   version 1 on the request. Supply oriented RGB8 or RGBA8 bytes. Select
   raw token output or discard and greedy decoding. The 8192 prompt limit
   includes image cells. Generation is bounded to 512 tokens and the
   configured context. Chat formatting and output decoding belong to
   the caller. Cache reuse, speculation and batching are unavailable.
4. Image planning reads descriptors without accessing pixels. The
   incremental request charge is 19,200 bytes of canonical pixels and
   18,432 bytes of projected features per cell, plus 256 bytes for the
   attachment. Creation reserves both regions together. The caller can
   release all source buffers immediately. The worker borrows these
   regions synchronously, with request cancellation polled in encoding
   and at decoder layer boundaries. Request close frees the allocation.

### Native S-V3 evidence from 25 December 2026

On rtx-85b4 the installed provider from `b49f0a7` used the same two
RTX PRO 6000 Blackwell Max-Q devices and S-V2 checkpoint. GCC 13.3 and
CUDA 13.5.37 built the DSO. Only `ifn_infer_get_api` was exported as
a function. The 512-cell session reported 9,960,952,376 host bytes and
199,015,564,032 aggregate device bytes. These are admission quantities.
Vendor and device unknowns remain flagged. Reducing the device budget by
one byte rejected the session.

The client freed its padded RGB8 input before execution. Name, hat and
water responses matched all 8, 8 and 10 S-V2 tokens respectively, including
EOS. Cancellation before execution emitted zero tokens and callback
cancellation emitted one. A four-token text control matched before and
after on the same worker. Both devices returned to their initial 2 and
26 MiB with no compute processes. All four service states matched.
GCC and Clang mock protocol tests also covered RGBA8 ownership, allocation
failure, invalid spans, metadata options and partial preparation cleanup.

External evidence is in `/data/scratch/ifn-sv3.iYcQhmrj/run` on rtx-85b4.
The provider SHA-256 is `e7326751c959885d5f6f20a6d71e7222f8d8ad8eef4ce652949599178f09aa3e`.
The run log SHA-256 is `eebd8f33dfc7b507f04ff172c54ea79e6f514c767162ba00d0bcf48a7b15ed7c`.

To reproduce, use the S-V2 reservation variables, completed S-V2 work
directory and S-V0 CPU capture. Choose a fresh external RUN directory.

```sh
bash test/small_persistent/qualify-vision.sh "$PREFIX" "$RUN" --provider "$WORK" "$OUT"
```

This qualifies the direct singleton path on these fixtures only. The
S-V2 CPU-feature sensitivity still applies.

## S-V4 singleton HTTP

The [source-built host](../serving-vision.md#small-singleton-pilot) accepts
`small-vision` with the S-V3 installation. Startup sends just the vision
extension for aggregate-verified weights, preserves the provider's decoder
defaults and checks the prepared profile, processor, context, formats and
image budget before readiness. Mini keeps its artifact manifest and eager
vision execution. The HTTP adapter can use the image codec without admitting
function tools. The public configuration layout stays unchanged.

Build with `make serving-native`. Under the same exclusive reservation and
environment as S-V3, choose a fresh external RUN path and run from the root.

```sh
bash test/small_persistent/qualify-vision.sh "$PREFIX" "$RUN" --http "$PWD/.build/inkleberry-serve"
```

The client starts one authenticated loopback process with a fresh key
and checks refusal of missing credentials, malformed data, duplicate images
and tool choice. It compares both count endpoints with generation and
replays a greedy text control around the image requests and stream disconnect.
Check `exit-status`, `complete`, service snapshots and device guards together.

### Native evidence on rtx-85b4

The Linux GCC host from `15e31ce` ran with the S-V3 provider and its
three unchanged companions on two RTX PRO 6000 Blackwell Max-Q GPUs
(CUDA 13.5, 8,704 context, 512 cells). Server SHA-256
`d9c409ff3b8d3eaa1211d301001e4308078c0997cfb66304fdae287ae67838e5`.
Evidence lives outside the repository in
`/data/scratch/ifn-sv4.xfzCPpNL`.

The first run (`runa1`, harness `79d8b76`) used the same public RGB
logo and questions as S-V3. Chat Completions JSON, Messages JSON and
Chat Completions SSE agreed on all three visible answers. Both count
endpoints matched the usage reported by generation. Output lengths
include the terminal token.

| Probe | Input | Output | Answer |
| --- | ---: | ---: | --- |
| Name | 540 | 8 | Inkleberry Finn |
| Hat | 540 | 8 | A straw hat. |
| Water | 541 | 10 | The character is on water. |

Across these nine requests the admission-to-first-output interval was
5.82–6.20 s and total server elapsed time was 6.28–6.57 s. A disconnected
image stream retired as cancelled with cleanup complete. The same text
prompt (25 in, 32 out) took 0.874 s warm before images and 2.470 s on
its first replay after disconnect. Subsequent replays took 0.874 and
0.873 s. The first cold text request took 4.060 s.

The second run (`runa2`, harness `765ae1d`) reproduced all nine answers
and measured four image-to-text transitions in the order below. Each used
the same name question and the same three text replays. Times are seconds.
First output uses server admission as its origin. Total times are client
wall clock through response read.

| Image stream | First text output | First text total | Next two text totals |
| --- | ---: | ---: | ---: |
| Completed | 1.366 | 2.485 | 0.874, 0.872 |
| Disconnected | 1.366 | 2.503 | 0.875, 0.873 |
| Disconnected | 1.376 | 2.514 | 0.877, 0.873 |
| Completed | 1.368 | 2.468 | 0.873, 0.873 |

The first replay slowed down both before and after first output. Queue
time stayed below 3 ms. Cancellation alone cannot explain this result.
All text responses and usage matched. Both disconnects retired as cancelled
after seven tokens. All 29 admitted requests completed cleanup. Both runs
returned the GPUs to 2 and 26 MiB with no compute processes, unchanged
service states and passing UUID guards.

The second server log SHA-256 is
`3e1ea206bfc6605ca5d9dfd6ab7a70e06573214cbde7e5abdc35b2e107d95b15`.
The client log SHA-256 is
`6e03ef6e7241d74d88d7d6918ce8fa333bb59a0e92a1257aaee32ca840b12268`.

Keep latency-sensitive text on a separate worker. These observations cover
one RGB PNG, three prompts, standalone authentication and one hardware
pair. S-V5 follows up with length-matched text and image prefixes and
separate prefill and decode measurements. Broader quality,
gateway integration, multi-image input and speed parity remain unqualified.

## S-V5 transition and quality measurements

The S-V4 text probe is a 25-token prompt with 32 greedy output tokens.
After two warmups, each trial runs one 540-token prompt with eight output
tokens, then the probe and its immediate replay. The order is image,
text, text, image, repeated three times. Image uses the logo name question.
Text uses a list of routes padded to the same token count with the host
tokenizer. This controls sequence length and output budget. Different
content can select different experts even within a single modality.

The first process uses the S-V4 host and original S-V3 provider. It also
runs nine pinned 1280 × 640 crops from the Mini evaluation suite after all
timing trials. The score requires a normal stop and exact case-sensitive
text after stripping outer whitespace. A completed run can include wrong
answers. Inspect `quality.json` separately.

The second process uses the same server and a diagnostic provider linked
with the same device build. The wrapper reads both stripes' cumulative
expert uploads and bytes around each synchronous worker call. Prefill
includes first-token selection. Decode sums the next 31 calls on the
probe, excluding event delivery and retirement. The trace checks every
probe token ID against its first execution within the diagnostic process.
The normal host checks response and usage stability without tracing.
The diagnostic library writes token IDs to a private log. Use only these
public fixtures and never deploy it.

### Reproduction

Use the S-V4 environment, a verified Small device build in `DEVICES`,
the original vision installation in `PREFIX`, the server executable
in `SERVER` and fresh external directories. `FIXTURES` contains the
original `suite.json` (SHA-256
`17552e6eb93e3b4b482839bfb4dd398a3b4ea2adcbf3bfcca45005a2d1e91dee`)
and its two pinned crop PNGs from `tools/vision_eval_fixtures.py`.
Rendering with another Chrome version can change the hashes.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$TRACE"
bash test/small_persistent/qualify-vision.sh "$PREFIX" "$RUN1" --transitions "$SERVER" "$FIXTURES"
bash test/small_persistent/qualify-vision.sh "$TRACE" "$RUN2" --transitions "$SERVER" --trace
```

Check each exit status, completion marker, guard results and service snapshots.
`samples.json` records nanoseconds, counts and bytes. Use only the six
`first` and six `repeat` records per arm for transition comparisons.

### Unmodified provider results

On rtx-85b4 the S-V4 host and original S-V3 provider ran the harness from
`9f09587` on both RTX PRO 6000 Blackwell Max-Q GPUs with CUDA 13.5, the
pinned checkpoint, 8,704 context and 512 cells. The table shows medians
and observed ranges in milliseconds. Run time covers the provider's
`request_run` call. First output starts at admission.

| Previous prompt | First output | Probe run | Immediate replay run | Paired run penalty |
| --- | ---: | ---: | ---: | ---: |
| Logo | 1,363 (1,347–1,370) | 2,478 (2,467–2,511) | 874 (873–889) | 1,604 (1,583–1,635) |
| Route list | 1,094 (1,093–1,098) | 2,110 (2,101–2,145) | 880 (873–889) | 1,233 (1,213–1,265) |

Pairing adjacent unlike trials, the image arm added 369 ms (321–398)
to probe runtime and 268 ms (253–276) to first output. Queue time
never exceeded 0.51 ms on these probes. Most of the observed slowdown
also occurs after the text list. Six pairs in one process describe these
two specific prompts. They cannot establish a general image penalty or
a population confidence interval.

All nine additional answers matched exactly. The dispatch crop returned
`13:20`, `B17` and `Review`. The warehouse crop returned `16:50`, `B12`
and `Queued`. Small returned `UNKNOWN` for the absent load, cropped-out
banner and undisplayed phone number. This covers two synthetic screenshots
at the 512-cell cap. Full-page screenshots, JPEG, multi-image requests
and gateway deployment remain outside this evidence.

### Where the time went

Expert cache turnover is the leading explanation. The first probe after
the logo uploaded 51.45 GiB of expert weights across both devices, compared
with 39.44 GiB after the route list. All immediate replays uploaded zero.
The counters were identical across all six trials per arm. Every probe
reproduced the same 32 token IDs. These are expert payload sizes recorded
by `ifn_upload` in `experimental/small/host/cache.h`. They exclude other
traffic and cannot measure how much transfer overlapped computation.

| Previous prompt | Phase | Uploads | GiB | First probe ms | Replay ms | Paired penalty ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logo | Prefill | 1,457 | 28.59 | 1,367 | 310 | 1,056 (1,019–1,062) |
| Logo | Decode | 1,223 | 22.85 | 1,118 | 568 | 548 (515–586) |
| Route list | Prefill | 1,085 | 21.37 | 1,094 | 306 | 788 (779–789) |
| Route list | Decode | 951 | 18.06 | 1,029 | 567 | 461 (445–476) |

Each timing column is a median. Ranges cover all six paired differences.
The diagnostic paired image-minus-text runtime gap was 362 ms (284–404),
consistent with the unmodified run. Both phases slow down. The extra cost
persists without image processing on the probe itself. Before changing
cache policy, test whether the same pattern holds for other routes,
prompt lengths and images. Keep latency-sensitive text separate.

Both runs completed all retirements, left no compute processes, restored
2 and 26 MiB device occupancy and preserved the four service states.
External evidence is in `/data/scratch/ifn-sv5.QaTr4QY3` on rtx-85b4.
The diagnostic build used `75c481c` and the S-V3 device objects.

| Evidence | SHA-256 |
| --- | --- |
| production/samples.json | `abee3f2241cf69eaef2a256d7bb43be4cfae1b0dc92c74ea7d033e17162f93be` |
| production/quality.json | `c73d7a2208538ce0a0aaa1acf9096a7c1a107dad219fa76c77ee968d80b18d6d` |
| diagnostic/samples.json | `287813cd0bd4395d417540970eb680e8839a1417dc6853d5913f5a348a3941f1` |
| libinkleberry-small-trace.so | `88f4a57897f90d3e5e802833b51887a93fec5f7d770dd619649ede14a1316a3a` |

## S-V6 expert retention

The question is how much of the S-V5 traffic is already required when
the 25-token text probe starts. An expert here is one layer and expert
index. Each pair belongs to one device and one encoding pool.

### Method

Use the S-V5 server, checkpoint, device objects, reservation variables
and pinned fixtures. Use a fresh diagnostic installation and run directory.
From the repository root on Linux with Python 3.10 or later, run the
following under the same pilot rules.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$TRACE" --retention
bash test/small_persistent/qualify-vision.sh "$TRACE" "$RUN" --retention "$SERVER" "$FIXTURES"
python3 -B test/small_persistent/retention_report.py "$RUN" > "$RUN/retention.json"
```

The diagnostic build records the resident set and the experts used after
each synchronous forward. An expert's per-stripe timestamp advances on
use and survives eviction. Comparing it with that stripe's clock before
the call identifies even keys used and evicted within the same call.
This depends on the current singleton cache implementation. Mask capture
and logging occur after the timer stops. Keep the token and routing traces
private and the diagnostic library out of deployments.

Two initial probes warm the worker. Each trial sends a preceding request,
the fixed text probe and an immediate replay. Six blocks place each of
the six preceding requests once in every position and balance adjacent
pairs within blocks. The logo and route list use 540 input and eight
output tokens. The dispatch and warehouse departure lookups and their
text control use 561 input and seven output tokens. A separate 128-token
city list with eight output tokens tests a shorter, repetitive workload.
It changes both length and content. No comparison isolates length alone.

For each probe, take the union of all experts used by prefill and the
31 subsequent decode steps. Count each key absent at entry once, charging
it to the phase of first use. These uploads are unavoidable given the
starting cache state. Subtract them from measured uploads to count
additional transfers caused by replacement during the probe. This
includes resident keys evicted before first use and keys loaded repeatedly.
The count does not establish that all additional transfers can be avoided
with the same slot budgets. The report checks trace alignment, payload
sizes, repeated expert sets, output IDs and HTTP retirement.

### Native results on rtx-85b4

The S-V4 server ran the diagnostic singleton build from `9ae7566`
with the same S-V3 device objects and S-V5 configuration on both RTX
PRO 6000 Blackwell Max-Q GPUs. Capture used `f2a2bb4` and offline analysis
used `1730e27`. No production code, eviction policy or resource limits
changed. The cache holds immutable weights. Request KV and conversation
state remain isolated.

The probe uses 5,543 distinct layer/expert pairs. In the table, the
two retention columns count probe keys still resident after the preceding
request's prefill and at the end of that request. The last three columns
describe the probe itself. Extra uploads are those above the number of
distinct keys missing on entry.

| Preceding request | After prefill | At probe entry | Missing | Extra uploads | Total uploads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logo, 540 | 3,164 | 3,260 | 2,283 | 397 | 2,680 |
| Routes, 540 | 3,968 | 3,967 | 1,576 | 460 | 2,036 |
| Dispatch, 561 | 3,343 | 3,418 | 2,125 | 367 | 2,492 |
| Warehouse, 561 | 3,359 | 3,412 | 2,131 | 364 | 2,495 |
| Routes, 561 | 3,964 | 3,962 | 1,581 | 465 | 2,046 |
| City list, 128 | 5,456 | 5,433 | 110 | 86 | 196 |

Counts were identical across six trials per arm. All probe experts were
resident before every preceding request. Its prefill caused most of the
loss. For example, logo decode evicted another 180 probe experts while
bringing back 276. All 36 immediate replays had zero uploads. Expert
sets and greedy IDs matched per forward across repetitions of each input.

The following diagnostic timings exclude the first block because Linux
CPU checks overlapped it. Values are medians in milliseconds over the
remaining five trials per arm. Total sums timed worker calls within a
trial. The penalty shows the median and range of paired differences.
These are descriptive timings without a production speed claim.

| Preceding request | Probe prefill | Probe decode | Probe total | Replay total | Paired penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logo | 1,368 | 1,107 | 2,477 | 874 | 1,604 (1,580–1,624) |
| Routes, 540 | 1,094 | 1,026 | 2,114 | 873 | 1,240 (1,232–1,278) |
| Dispatch | 1,278 | 1,099 | 2,381 | 874 | 1,505 (1,491–1,515) |
| Warehouse | 1,282 | 1,096 | 2,377 | 873 | 1,505 (1,495–1,521) |
| Routes, 561 | 1,103 | 1,007 | 2,099 | 873 | 1,226 (1,215–1,269) |
| City list | 349 | 658 | 1,006 | 878 | 132 (121–133) |

For these images, 85–86% of probe uploads were required at entry. Even
eliminating all additional replacements during the probe would leave that
traffic. This fraction measures upload counts, not time saved. The next
experiment should test bounded retention during the preceding prefill
against the existing policy at fixed capacity. Measure both requests and
include unrelated follow-up prompts to detect costs shifted to other work.
No change to the pilot is recommended from a single repeated probe.
[S-V7](small-vision-retention.md) tests a decayed score floor and adds
unrelated follow-ups with a separate diagnostic library.

All 110 requests retired cleanly. The guards passed before and after the
run. The two devices returned to 2 and 26 MiB with no compute processes
and all four service states unchanged. Evidence on rtx-85b4 is under
`/data/scratch/ifn-sv6.btvakpo9/runa`.

| Evidence | SHA-256 |
| --- | --- |
| Diagnostic provider | `33a7f7883433dc146e97cab3b04e141d90e39c2d1bb8d2771c029519b7db2838` |
| server.log | `1150bfc6571f24b8487c547addf7f00b35eb64de181a9dda23a507ef51c4df00` |
| retention.json | `afbd78a818d5fd3ae9774a6485b73fd6204ef26090eb4370b1e72570e67d67b0` |
