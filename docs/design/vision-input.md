# Inkling-2-Mini vision input

**Status: phased implementation, 9 December 2026. V0 and reference-feature controls are implemented; native encoder and image serving remain unavailable.**
Baseline: v0.3.0, `3b841673223031cf87d4d28eac80ffec461fa5ee`.
The proposed first product increment is opt-in, single-image, singleton AR
image-to-text inference. It is not image generation. Text-only defaults, kernels,
goldens, numerical profiles and performance remain protected.

## 1. Decisions proposed for approval

- Extend `/v1/chat/completions` with ordered text/image content parts. Do not add
  `/v1/images/generations` or a second inference stack.
- First support one image occurrence across the complete request history, supplied
  as inline PNG/JPEG. The library/provider accepts host RGB8/RGBA8 pixels.
- Preserve the checkpoint's BF16 vision weights; use explicit, reference-qualified
  accumulation/rounding. Do not quantize the encoder in the first increment.
- Keep one loaded text model and one GPU execution owner. Vision weights/workspace
  load only with explicit enablement, before readiness, never implicitly on a request.
- Initially admit image requests only with latency/AR, no prefix reuse, no batch,
  refill, speculative decoding or vision CUDA graphs. Reject unsupported combinations;
  never downgrade a request. Existing text-only configurations remain supported.
- No server-side HTTP/file fetching, persistent uploads, image cache, video, audio,
  PDF rendering or new storage/service dependency. HS access policy stays external.
- Reuse existing GEMM, allocator, loader, admission, cancellation, stream and
  retirement mechanisms. Add only vision operations that have no equivalent primitive.

These are reviewable launch constraints, not permanent model limitations. A later
increment qualifies multiple images, grouped decoding and speculation separately.
No runtime code, headers, dependency pins, model files or serving settings change
in this design PR.

## 2. Discovery and authoritative reference

The existing checkpoint is `thinkingmachines/Inkling-2-Mini` at
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, matching the installed c9d028302cd0
snapshot. Do not silently upgrade it to current model-repository main.

Read-only safetensors-header inspection found **422 `model.visual.*` tensors**, all
BF16, occupying **636,512,256 bytes** (about 607 MiB). This is tensor storage, not
measured total additional VRAM or load-time peak. The current loader deliberately
skips this namespace in `src/model/inkling.c`; vision is not implemented.

| Item | Observed geometry/behavior |
| --- | --- |
| Backbone | 23 transformer layers, hidden 1024, 16 heads, head dimension 64 |
| Native patch | 20×20 RGB, linear weight `[1024,1200]` |
| Merge | 2×2 native patches per language-model image token |
| Positions | Learned 32×32 table, bilinear interpolation; axial 2D RoPE |
| Encoder attention | Non-causal, per-image boundary, includes a class token |
| Norm/MLP | Biased LayerNorm, epsilon 1e-5, layer scales, GELU, width 4096 |
| Projector | Concatenate four 1024-wide patch features; 4096→4096→2304 with GELU, no projector bias |
| Image placeholder | Token 200054, `<|unused_200054|>` |
| Decoder input | Normalized text embeddings; image slots replaced by projector output |

The `temporal_patch_size=2` field in the checkpoint is not permission to double
still-image patch channels: the observed patch weight has 1200 inputs. Video is
outside scope. Resolve legacy config aliases such as `native_patch_size` and
`adapter_merge_size` explicitly and validate actual tensor shapes.

The pinned reference is Transformers commit
`2ee140de2a64a4fcfc9a31a1f8d81422c9343ba7`. Mini uses the shared Inkling2 image
processor/vision implementation. [Reference pins](vision-reference.json) record
source URLs and SHA256 values. The [V0 CPU qualification](../validation/vision-v0-2026-12-09.md)
now records executed preprocessing comparisons and reference projector export;
native decoder handoff, encoder parity, throughput and vision tasks remain pending.

Before generating golden fixtures, V0 must pin Python, PyTorch, TorchVision,
Pillow and reference attention backend as well. Use an isolated environment;
never install/upgrade global inference dependencies. Confirm checkpoint-name
conversion and exact reference configuration before exporting tensors.

## 3. Preprocessing contract

### Geometry and token accounting

The inspected processor **does not resize to 40×40**. That is its token-cell size.
For an oriented image of width W and height H:

```text
columns = ceil_div(W, 40)
rows    = ceil_div(H, 40)
N       = rows * columns             # language-model image tokens
S       = 4 * N + 1                  # vision sequence, including class token
image_grid_thw = [1, rows, columns]
```

Implement ceil division and all products with checked arithmetic; do not rely on
`W+39` being representable. Count N, not S, in decoder context and prompt usage.
Text, role/channel delimiters, generation prefix and reserved completion also count.

| Input | LM image tokens N | Vision positions S |
| --- | ---: | ---: |
| 1×1 | 1 | 5 |
| 40×40 | 1 | 5 |
| 41×41 | 4 | 17 |
| 1920×1080 | 1296 | 5185 |
| 3840×2160 | 5184 | 20737 |

No implicit crop, thumbnail, downscale, tiling-as-independent-images or clipping.
An over-budget image is rejected with a useful limit; callers may explicitly
prepare a different image. Any later resizing policy needs its own processor
identity, reference fixtures and token-count contract.

### Pixels, transparency and layout

1. Decode supported files and apply EXIF orientation once. Raw C pixel inputs
   are already oriented, top-left origin, positive row stride.
2. Convert grayscale/palette formats to RGB/RGBA. First reject CMYK/YCCK JPEG,
   animated PNG and unsupported bit depths rather than approximate silently.
3. For RGBA, use the model processor's 8×8 checkerboard, alternating 204/153.
   Each RGB channel is `(rgb*alpha + bg*(255-alpha) + 127) / 255` using integer
   division. Do not substitute black/white compositing or premultiplied input.
4. Pad right/bottom to whole 40×40 cells with **-1 in the 0–255 domain**, then
   normalize. The fused reference transform is `(pixel-127.5)/127.5` in FP32.
   Padding is approximately -1.007843, not black (-1); do not clamp it.
5. Produce row-major `[N,40,40,3]` cells. Split each into four 20×20 patches in
   block-major order; channels remain innermost. Cast to BF16 at the pinned
   reference boundary, not FP16.

Reference loading needs care: already-loaded PIL objects preserve transparency
through the model-specific checkerboard path, whereas generic string/URL loaders
can convert to RGB first. Our canonical reference invocation uses explicitly
oriented PIL RGB/RGBA objects, with alpha preserved, passed to the pinned processor.
Export that invocation with the fixtures. Do not compare it against an upstream
loader that already discarded alpha and call the difference a kernel defect.

For identical decoded pixels, integer transforms, grid, index order and token
IDs must agree exactly; FP32 normalization/casting is checked against frozen
rounding fixtures. JPEG decoder differences are a separate codec test, not a
reason to loosen encoder tolerances. Pin the selected decoder and track its
RGB output independently of vision math.

## 4. Model execution and kernel boundaries

```text
encoded bytes -> optional host codec -> owned RGB/RGBA
               -> CPU grid/normalization/patch plan
               -> BF16 patch projection + interpolated position embeddings
               -> class insertion + pre-LayerNorm + 23 vision blocks
               -> remove class + 2×2 merge + projector
               -> replace image slots AFTER text embedding normalization
               -> existing decoder prefill -> existing AR decode/output
```

Per vision block: LayerNorm, Q/K/V with biases, axial 2D RoPE, non-causal attention,
output projection, scaled residual, LayerNorm, GELU MLP and scaled residual. Use
actual config defaults and tensor roles, not an approximate generic ViT.
Positions are block-major native-patch coordinates offset by one; the class
position is (0,0). Learned position interpolation is bilinear with
`align_corners=False`. Do not reuse the text decoder's position/attention rules.

Reuse cuBLAS and suitable existing copies, casts, allocation and stream helpers.
The text model's RMSNorm, causal/sliding attention, sinks, head geometry and
activation functions are not interchangeable with vision's operators.
New operations likely include patch packing/interpolation, biased LayerNorm,
axial RoPE, GELU and a bounded non-causal softmax path. Confirm this inventory
before writing kernels; no new fused performance kernels for the first parity gate.

Do not allocate a full `[heads,S,S]` score matrix at the launch limit. Use a
correctness-oriented query-tiled attention baseline: bounded query rows against
all keys of the same image, stable full-row softmax, then V multiplication.
cuBLAS supplies GEMMs; keep FP32 reduction and BF16 cast points explicit. This
bounds score scratch without pretending the quadratic compute cost disappears.
Tile size is an execution parameter measured during qualification, not an SLA.

Use separate explicit identities for preprocessing (`inkling2-still-grid40-v1`)
and encoder arithmetic (`inkling2-vision-bf16-v1`), with model/projector hashes
binding geometry and weights. Freeze accumulation/cast points during V0/V1; the
existing decoder profile is a separate choice and does not change with an image.

Projector output replaces the already-normalized text embedding row. **Do not
apply text embedding normalization to image features again.** Add a narrow optional
input-embedding override at existing forward-phase boundaries; no second decoder.
Handle both batched prompt chunks and scalar prompt tails, including image spans
crossing chunk boundaries or occupying the final prompt position. Release text-only
calls keep the original branch/launch trace. After prompt consumption, ordinary
decode must not accidentally reuse an image-row override. Use an uncaptured
path for image encoding and prompt rows needing overrides, including scalar tails.
Do not patch or silently recapture released text decode graphs to carry images.
Existing AR decode graphs may resume only after the override is cleared and the
proper stream dependencies are satisfied; qualify that transition explicitly.

Retained CUDA kernels stay byte-pinned. New project-owned vision operations belong
in separate files/bridge entries; never expand native adaptation maps to hide
algorithm edits. Extend the existing CUDA ABI schema/generator and Make source
graph instead of creating a second build system.

## 5. Library/provider ABI

Keep the core ABI major and all existing record layouts. Add an optional
`include/ifn_infer_vision.h` contract, discoverable through `query_extension`.
Use generic image/pixel/spans, not JSON, URLs, Keel objects or Torch types.

Proposed identifiers, to confirm against the registry before implementation:

| Namespace | Proposed addition |
| --- | --- |
| Capability mask | `IFN_INFER_CAP_IMAGE_INPUT`, next free bit 11 |
| Backend query | ID8, `IFN_INFER_EXT_VISION_API`, table version 1 |
| Request extension | ID9, `IFN_INFER_EXT_IMAGE_INPUT`, record version 1 |
| Model extension | ID4, `IFN_INFER_EXT_VISION_MODEL`, record version 1 |

IDs are namespace-qualified: model/request/query IDs are not one flat registry.
Unknown, duplicate, wrong-version and nonzero-reserved inputs fail explicitly.

Illustrative data records (design only):

```c
typedef struct {
    ifn_infer_in hdr;
    uint32_t width, height, pixel_format, reserved; /* RGB8 or RGBA8 */
    uint64_t row_stride;
    ifn_infer_bytes pixels; /* host bytes; no device pointer or file path */
} ifn_infer_image_v1;

typedef struct {
    ifn_infer_in hdr;
    uint64_t first_token, token_count;
    uint32_t image_index, reserved;
} ifn_infer_image_span_v1;

typedef struct {
    ifn_infer_in hdr;
    ifn_infer_array images; /* image_v1 records */
    ifn_infer_array spans;  /* image_span_v1 records */
} ifn_infer_image_input_v1;
```

Use the existing `IFN_INPUT_TOKENS`, raw-token output and `request_create` with
that typed request extension. This fits the existing serving raw-token envelope;
it avoids a new input kind, second request handle or duplicated public tool-message
schema. C callers provide canonical tokens and pixels; packaged serving uses the
shared model prompt adapter. A convenience renderer may evolve separately without
making the provider parse HTTP JSON.

The discovered vision table supplies `capabilities(session, out, error)` and
`plan(session, input, request_config, out_plan, error)`. Capabilities report enabled
formats, processor/profile identity, limits and supported execution combinations.
The model-options record carries enablement, processor-profile identity, maximum
image occurrences/tokens and expected config/processor/template hashes. It does
not select a JPEG implementation or HTTP policy.

Planning is CPU-only, non-mutating and allocation-free for bounded metadata; it
checks spans/context and reports host/device incremental and peak requirements,
plus existing vendor/unknown flags. It performs no image decoding or GPU admission.
Creation/run/cancel/progress/result/close reuse the base API.

Validate strides, pointer/count extents, sizes and overflow before copying. Validate
image indices, sorted non-overlapping spans, exact N matching, and canonical image
placeholder coverage in **both directions**: every placeholder token must belong
to a declared span, and every token inside a span must be the canonical
placeholder. Reject raw caller placeholders outside spans, including text-only
requests. Span metadata excludes role/channel delimiter tokens. Literal marker-
looking HTTP text remains ordinary text, never an implicit image slot.
`request_create` copies token/pixel payloads into request-owned storage before
returning success, so callers may release their input immediately. Count temporary
copy overlap in peak planning. Failed creation returns a null handle and releases
partial host allocations. No unnegotiated zero-copy borrow is added.

Model vision enablement explicitly binds the processor identity and limits. It
validates all 422 vision roles/shapes/dtypes and reuses the already verified
immutable checkpoint mapping. The existing text-only role-exclusion path stays
unchanged when disabled. Config/processor/template hashes join the vision identity;
whole-checkpoint verification already covers these weight bytes. Extend metadata
verification via the new record, without rewriting the existing artifact-manifest
layout or weakening required verification.

Initial vision requests permit the existing Inkling decode-options extension plus
ID9, within the current two-request-extension limit. Batch+vision would require a
separately reviewed combination/limit change; do not silently raise it now.

## 6. Ownership, memory and cancellation

| Resource | Owner and release boundary |
| --- | --- |
| Immutable vision tensors | Model, shared by requests; freed after session/children close |
| Compressed input and structural plan | HTTP envelope; queue rejection or final envelope release |
| Decoded pixels/canonical tokens | Prepared envelope then copied request payload; bounded peak overlap |
| Vision arena/features | Session-owned reservation, exclusively leased to current request; contents never shared across requests |
| CUDA work/stream references | Current worker/request; physical completion required before reuse/free |
| Output and terminal result | Existing per-request rings/seal; terminal publication does not authorize arena reuse |

Model/session planning reserves weights, staging, positions, Q/K/V, MLP, tiled
scores, features and the existing decoder arenas. Do not count the decoder or
resident model twice. Include host decoding/preprocessing and temporary payload
copies; vendor workspaces keep their unknown estimates/headroom. Reserve on
explicit preparation before readiness; no per-token or surprise per-image device
allocation. Missing memory fails preparation cleanly.

Queue ownership must charge compressed bytes and bounded preparation/copy peaks
before acceptance. Do not grow an admitted envelope beyond its reservation.
Use the existing worker preparation hook for pixel decompression and patch work;
no unbounded task pool, detached decoder or second GPU owner. Check cancellation
before/after codec calls, between CPU chunks, vision layers/query tiles, and before
decoder prefill. The current end-to-end deadline starts before queueing/media work;
it is not restarted after encoding.

An active codec/driver call is not forcibly preemptible. A timeout requests
cancellation, retains referenced resources and joins/drains under existing rules.
CPU format/allocator failure is request-local; unrecoverable device failure follows
existing poisoned-session/cleanup-pending behavior. Never replay partially executed
work through a different numerical path. Clear request-specific override bindings
before the next text/image request. Keep results immutable through cleanup retry.

`input_tokens_processed` continues to mean synchronized decoder-prefill progress;
vision processing alone does not advance it. Add separate bounded-cardinality
media/vision timing and token metrics, not invented prompt progress.

## 7. HTTP, counting and decoding

Accept ordinary string content unchanged. Image-enabled requests additionally accept
ordered content arrays with text and OpenAI-style inline image parts:

```json
{"model":"inkling-mini","messages":[{"role":"user","content":[
  {"type":"text","text":"Read the error shown here."},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"auto"}}
]}],"max_tokens":256,"stream":true}
```

The first HTTP gate supports inline PNG/JPEG in **user messages only**, with one
image occurrence across the entire request history. Reject tool-result,
assistant/system/developer images at this gate. Tool-result images require a
separate qualification milestone, including linked call identity and existing
tool capability validation; checkpoint support alone does not enable them.
Preserve reasoning policy and exact part ordering. Do not flatten image content
into text or trust image-marker-looking user strings as structural slots.

Extend the existing Inkling model prompt/tool adapter with a shared ordered-parts
renderer used by generation and counting; do not create a second chat template.
It emits the image channel, N image placeholders, and its normal end delimiter;
only the placeholder interval receives the embedding override. Prompt-rendering
options are consumed by the adapter, not incorrectly passed as nonzero chat flags
to the provider's raw-token path. Use the existing raw-token output adapter for
JSON/SSE text/reasoning/tool output. No image output is promised.

Only inline PNG/JPEG data URLs initially. Reject external URLs, file paths,
redirects, upload references and non-default `detail=low/high`. No outbound fetch
code is needed. MIME/magic must agree; enforce strict base64 and duplicate-field
rules. Authentication and HS gateway-managed trust boundaries are unchanged.

Use a small optional host codec adapter: `probe` returns validated format/geometry
under byte/scan bounds; `decode` writes oriented RGB/RGBA under checked capacities.
The inference library does not depend on JPEG/PNG libraries. A PNG/JPEG-only,
no-stdio stb_image build is a candidate, not an approved dependency pin. Before V4,
confirm allocator routing, dimension controls, canonical pixels, fuzz history and
license/pin before selection; reject a decoder that cannot meet the contract.
No untracked heap, process-global mutable decode state or library process exit.

`/tokenize` uses bounded base64/header/EXIF probing and the same canonical renderer
and N calculation, without pixel decompression, vision encoding, GPU admission or
worker scratch. It returns the existing full `count` and actual `max_model_len`;
never truncate to capacity. It predicts layout, not complete entropy-stream decode
validity. Corrupt compressed pixels may still be rejected during worker preparation;
decoded geometry must match the probed plan. Do not accept client-supplied counts.
For valid images, generation prompt usage must equal count exactly.

No decompression runs on the protocol loop. CPU probing/counting remains bounded
and must pass loop responsiveness tests at the configured body limit. If this
fails, reduce initial supported caps or explicitly design bounded deferred CPU
counting; do not quietly run expensive transforms on the network callback.

Proposed conservative launch limits, to measure before shipping:

| Limit | Initial proposal |
| --- | --- |
| Image occurrences/request | 1 |
| Encoded image bytes | 2 MiB |
| Vision-enabled HTTP body | 4 MiB; text-only defaults unchanged |
| Oriented dimensions | Nonzero, each at most 4096 |
| Padded LM image tokens | 2048 is a provisional measurement point, not an approved launch cap; also bounded by remaining context/output reservation |
| Formats | 8-bit still PNG/JPEG; reject unsupported modes/animation |
| Image transform | Exact grid/padding policy; no automatic reduction |

These are proposed operational limits, not model maxima or approved launch caps.
At 2048 image tokens, the encoder processes 8193 positions across 23 full-attention
layers. Query tiling bounds scratch but does not remove quadratic attention work.
Before choosing the launch cap, measure encoder latency, cancellation latency and
queued text-request worker delay on the reserved RTX. HTTP loop responsiveness
alone does not qualify worker availability. 1080p has 1296 image tokens; 4K has
5184. Effective end-to-end bytes are the minimum of proxy/HS/backend limits:
HS currently defaults to a 4 MiB body cap. Any larger deployment contract needs
separate HS configuration/review. Account for connection body buffers, queued
compressed envelopes and worker peaks in the host budget, not only live images.

Keep existing auth/queue/deadline errors. Add specific bounded errors: malformed
image or unsupported profile 400, unsupported format 415, configured image/body
limit 413, context overflow 400, overloaded admission 429, unready/device failure
503. Never log data URLs, pixels, OCR output, filenames, EXIF or image hashes by
default. Image identity used for integrity/cache is internal, not a metric label.

## 8. Isolation, caching and later concurrency

First vision sessions reject prefix-cache-enabled, speculative and throughput
parents explicitly. Default text-only parents retain all released configurations.
Do not silently enable vision on a text server, disable an existing feature, change
a request's numerical profile, or substitute text-only processing for an image.

Later cache keys must cover authenticated trust domain, canonical image content,
orientation/alpha/preprocessing identity, image order/spans, weights/projector and
text/template identity. Same text or placeholder IDs are not a cache key for images.
No cross-principal feature cache is introduced here. Test A-image/B-image/A-image,
changing dimensions and cancellation before any cache promotion.

Later batched decoding must keep private images/features and explicit encoder and
decoder numerical profiles invariant under lane occupancy. Vision attention may
never cross image boundaries. Multiple images and interleaving need explicit
segment tables and admission costs. MTP must prove image-conditioned target/draft
prefill/tap consistency and cancellation/verification frontiers; prior text-only
MTP qualification does not settle it. Chunked media/vision prefill fairness, graphs
and caching are distinct follow-ups, not switches enabled by the first ABI.

## 9. Qualification and promotion gates

| Gate | Required evidence |
| --- | --- |
| CPU preprocessing | Exact grid, orientation, alpha, padding sentinel, patch/token/spans; FP32/BF16 conversion fixtures with fixed rounding; odd/tiny/boundary sizes, noncontiguous rows, overflow and OOM |
| Reference operators | Patch/position/class, every norm/attention/MLP/residual, merger/projector against pinned reference and selected independent FP32 probes |
| Decoder handoff | Image overrides after text normalization, scalar tails/chunk boundaries/final position, teacher-forced decoder states/logits and context/usage parity |
| Semantics | Generated non-confidential OCR, screenshots, charts, object/colour/spatial tasks; long coherent output and complete tool turns; separate held-out task score from engine fidelity |
| Lifecycle | Cancel during media, vision, prefill/decode; queued disconnect; timeouts; CUDA sync/free fault; cleanup retry, shutdown, next-request recovery; unchanged terminal ownership |
| Serving | Both auth modes, quotas, count parity, invalid/compressed bombs, body/host budgets, stream backpressure, live text peer and readiness responsiveness |
| ABI/distribution | Old C/C++ consumers unchanged; optional table discovery; malformed versions/arrays; allocator fault schedules; installed/extracted source/embedding/native consumers |
| Regression/performance | Exact released text-only goldens and launch traces; like-for-like singleton throughput/TTFT and memory with vision disabled, then measured enabled/mixed workload costs |

Integer geometry/order/token gates are exact. Establish floating-point error
budgets on independent references **before** accepting a CUDA implementation:
max/relative/RMS error, cosine similarity where meaningful, non-finite checks,
first-divergent operator and teacher-forced logits/top-token margins. Pin eval/no-grad
mode, reference dtype, TF32 policy and attention backend; an accidental reference
backend change is not a new golden. Use calibrated
BF16 error budgets, not universal bit-identical HF generations or a tolerance
loosened after a failure. Any different accumulation profile is explicit and
independently qualified. Legacy text goldens remain exact and are never replaced.

Performance gates reuse the existing benchmark identity/repetition machinery and
its measured tolerances; establish the v0.3.0 baseline on the same device first.
Report codec/CPU preprocessing, vision encoding, decoder prefill, TTFT, decode,
peak/settled host/VRAM, cancellations and loop/peer latency separately. No claimed
throughput gain or encoder VRAM figure follows from this design.

Use existing pinned TLA+/Lean infrastructure one scope at a time: extend
preparation/retirement for media/feature ownership and pending CUDA completion;
use Lean for checked grid/span/budget arithmetic and actual C schedules/mutants for
correspondence. Do not claim formal verification of JPEG parsing or GPU numerics.
Fuzz codec/metadata, base64, token spans and independent ABI boundaries under
ASan/UBSan; use TSan for preparation/cancel/teardown schedules.

The initial native qualification target is an explicitly reserved RTX PRO 6000
`sm_120a`. GB10 and experimental Ampere require separate checks; old text-only
results do not qualify new vision kernels. No production service pause, model run,
new tool installation or rollout is authorized by this design task.

## 10. Repository placement and implementation sequence

| Area | Proposed home |
| --- | --- |
| Public typed image extension | `include/ifn_infer_vision.h`; no transport/codec types |
| Geometry/processor/role inventory | `src/model/vision_*.c`, shared with CPU count/render planning |
| Provider request validation/ownership | `src/infer/infer_vision.c`, existing request/session/model owners |
| Native vision execution and prompt override | `src/engine/engine_vision.*`, narrow existing forward-phase hooks |
| New checked CUDA operations | `src/cuda/` + project-owned `cuda/vision_*.cu`, existing `abi/cuda.json` generation |
| Optional codec + HTTP composition | Host media adapter under `src/serving/media/`, configured by `apps/serve/`; existing HTTP and Inkling prompt/tool adapters |
| Tests and oracle tools | `test/vision_*`, `fuzz/`, `tools/qualify_vision.py`; optional pinned reference exporter outside runtime dependencies |
| Build/distribution | Existing `config/sources.mk`, `mk/qualification.mk`, `config/package.json`, generated amalgamation and release checks |

Keep the CPU/image-planning subset usable without CUDA or an image-codec dependency.
Do not include all optional serving/codec code in the host amalgamation. Reuse shared
encoder/geometry helpers; do not clone converters or maintain an experimental
forward implementation alongside production after promotion.

| Milestone | Work and exit requirement |
| --- | --- |
| V0 — Reference and CPU contract | Pin oracle environment; inventory all tensors; freeze canonical RGBA/PIL invocation; exact CPU layout/token fixtures, bidirectional span validation and checked plans. Export pinned projector features before implementing native vision blocks. Codec selection remains a later serving concern. |
| Reference-feature handoff gate — before V1 | Inject those features through existing test-only numerical hooks after text embedding normalization. Compare prefill states and teacher-forced logits, including scalar tails/chunk crossings/final position, before implementing the 23 native vision blocks. Then run the next text-only request on the same loaded worker and require its existing golden after normal retirement/reset, without restarting or repairing worker state. Requires a reserved GPU; CPU fixtures do not satisfy this gate. |
| V1 — Encoder/projector | New native vision owner, bounded attention and operator probes; reference parity, OOM/cancel/cleanup and memory accounting. No public HTTP yet. |
| V2 — Native encoder/decoder integration | Replace reference features with native encoder output; both prefill paths, normalization boundary and image-conditioned AR/logits/tasks; exact text-only regression and singleton performance gates. The reference-feature handoff has already passed before V1. |
| V3 — Optional provider | Negotiated records/table, required-feature checks, copied inputs, limits, installed C/C++ consumers and ownership/arithmetical verification. |
| V4 — HTTP/HS contract | Shared canonical parts, single-user-message inline PNG/JPEG decoding, exact count/usage, JSON/SSE, bounds/auth/cancel/restart in isolated packaged serving. HS changes/rollout remain external. |
| V5 — Initial product qualification | Reserved-device integrated tasks, mixed text/media responsiveness, long output and leak/endurance coverage; publish exact receipts before an opt-in vision release. |
| V6 — Follow-ups | Multi-image histories, then batching, image-conditioned MTP, caching/graphs and scheduling fairness, each independently designed/qualified. |

Implementation begins only after this design review. The first proposed change
is V0, not CUDA fusion or production rollout.

## Implementation progress

- [V0 preprocessing evidence](../validation/vision-v0-2026-12-09.md).
- [Reference-feature decoder controls](../validation/vision-decoder-controls-2026-12-09.md), including remaining numerical limits.
- [V1 model contract](../vision-model.md): strict roles and bounded scratch planning only; no native encoder execution or public enablement.

- [Complete private encoder](../vision-encoder.md): all 23 blocks and projector implemented. The explicit FP32 profile passes 13/13 frozen encoder cases; the original BF16 profile remains 5/13. Public vision remains disabled.
- [Private native decoder integration](../vision-native-handoff.md): explicit BF16-RNE handoff, both prefill paths, owned attachment retirement, same-input replay, image tasks and text recovery. Provider/HTTP integration is the next separate milestone.
