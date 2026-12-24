# Typed image provider API (V3)

The optional `ifn_infer_vision.h` extension composes the existing request lifecycle
with the qualified native FP32 vision encoder. It contains no codecs, URLs, files,
HTTP types, network stack or scheduler. Core ABI 1.x layouts remain unchanged.
Image support requires explicit model configuration; existing text defaults and
numerical profiles retain their behavior.

The following configuration and qualification details describe Mini.
For the source-built Small singleton, see the [S-V3 provider contract](design/small-vision-contract.md#s-v3-singleton-provider).

## Discovery and model configuration

Query `IFN_INFER_EXT_VISION_API` (backend query ID8), version 1. Check the returned
table extent/version as with other optional tables. `defaults` initializes a
`ifn_infer_vision_model_v1` with the FP32 numerical profile, pinned RGB/RGBA
processor identity, one image and a default maximum of 512 image cells.
The model option accepts up to 5,184 aggregate cells for native UHD input.
These are cell tokens, not pixels. It does not resize images. The 2,048-cell
private encoder qualification does not promote the initial provider admission cap.

Pass these options via model extension ID4 (`IFN_INFER_EXT_VISION_MODEL`). Model
logger, artifact manifest and vision options may coexist: at most three model
extensions, with duplicates/unknown IDs/versions/reserved fields rejected. Request
extension capacity stays at two. `required_features=IFN_INFER_CAP_IMAGE_INPUT`
without explicit options fails instead of implicitly enabling image loading.

The model validates all 422 vision roles, binds the checkpoint's existing mapping,
checks pinned config/processor/template file hashes before upload, and prepares
the FP32 owner explicitly. It releases the mapping only after successful native
preparation. Failed preparation retains resources/mapping for close retry. Existing
whole-checkpoint verification remains available through the artifact manifest;
verified fingerprints include the vision/profile metadata identity. Without that
manifest the API never claims the weights are checksum-verified.

The existing model device reservation includes the vision weights and named
arenas. CPU planning uses the shared role schema and native buffer enums, fixed
query tile 64 and checked limits. Host staging includes a bounded bookkeeping
allowance; vendor workspace remains explicitly unknown. The normal charged
allocator enforces actual model/session host budgets throughout preparation and
request creation. Encoder creation is behind a narrow native composition helper;
CUDA backend/quantization internals do not enter the provider contract.

## Requests and planning

Create a normal `IFN_INPUT_TOKENS` request, with canonical chat tokens supplied by
the caller. Add request extension ID9 (`IFN_INFER_EXT_IMAGE_INPUT`):

- One `ifn_infer_image_v1`: already oriented RGB8/RGBA8 host pixels, positive row
  stride, byte extent, width and height. Alpha uses the existing pinned processor.
- One `ifn_infer_image_span_v1`: first token, exact image-token count, image index 0.
- Every canonical placeholder must be covered by the span; every covered token
  must be that placeholder. Text-only raw inputs with stray placeholders fail.

Versioned strided records, extents, overflow, context/output limits, image geometry,
span coverage, reserved fields and execution compatibility are checked before
publication. Raw-token output or discard is supported initially. Existing serving
model tools can interpret the raw tokens; the provider never parses HTTP messages.
Graphs, prefix reuse, batches and speculative decoding on image requests fail
explicitly. Text requests on the same loaded model retain their selected profile.

`capabilities` reports whether the actual session supports images. `plan` is
CPU-only, allocation-free and reads metadata/tokens, **not pixel contents**. It
uses the same request option and span validation and reports canonical pixel bytes
and additional owned host reservation. Normal token/request/ring storage is still
covered by existing budgets; resident encoder storage belongs to the model plan.

On successful `request_create`, the provider owns tokens, span metadata and a
canonical pixel copy. Caller buffers may immediately be overwritten/freed. No
borrowed input pointers survive creation. Failed creation releases partial copies
without incrementing the parent child count. The request keeps the existing
session/model lifetime chain; no second image request handle is introduced.

## Execution and retirement

The existing session lease covers encoding and decoding. Run/cancel/progress/
result/close use the base API, cancellation seal and terminal publication. The
native layer owns its feature-transfer attachment until synchronization; uncertain
completion retains resources and poisons the session. Model encoder destruction
waits for all sessions/requests, and failed native cleanup retains handles for
explicit retry. Terminal publication never licenses freeing pending GPU buffers.

C/C++ installed-consumer checks cover discovery, fixed layouts and model options.
Host tests cover copied inputs, malformed records/strides/spans, allocation failure,
cancellation/recovery and cleanup retry using fake native execution. A separate
installed public-ABI native client compares all three logo questions against V2
raw token sequences, checks exact usage, pre-run/active cancellation, same-worker
text goldens and verified model loading. Model/GPU evidence is required before
claiming native qualification; host tests alone cannot establish that.

HTTP PNG/JPEG decoding, prompt rendering/count parity, streaming/backpressure and
isolated packaged serving are the next milestone; this extension does not enable
an image HTTP endpoint by itself. Existing formal protocol models retain their
prior scoped guarantees; their source mappings are reviewed without claiming new
image numerical/DMA proofs.

## Executed RTX qualification

The installed public-ABI client passed on implementation `66f7d00a7dacbe4e7eba00a9d58dda38730e8044`:
three image responses match the existing V2 token sequences exactly, input/output
usage agrees, caller pixels/tokens/spans can be overwritten immediately after
creation, and six same-worker text-golden checks plus pre-run/active cancellation
pass. Both the normal and complete Compute Sanitizer run passed; zero GPU errors
and zero leaked allocations. The ordinary public inference ABI also passed
before and after this image client. Whole-checkpoint verification was enabled.

See the [scalar receipt](validation/vision-provider-2026-12-10.json). Bulk inputs,
outputs and logs remain external. hsctl restored the existing vLLM service. Its
first verification SSH probe timed out; the original failure receipt is retained.
A separate follow-up confirmed HTTP 200, active/running, zero restarts and the
original allocations. No provider failure or production deployment occurred.

CI initially found a test assuming exactly ten public headers. It now validates
membership against the canonical SDK manifest, including the new header. This
follow-up changes tests only; the native implementation above is unchanged.

## C23 provider boundary

Mini owns the ID8 table, metadata hashes, native encoder, execution constraints
and session lock. Under that lock it supplies an explicit image policy to
the [private image input interface](../src/infer/infer_vision_input.h).
Planning and creation use the same validation for cell and context limits,
vocabulary, image descriptors, placement and host storage. Planning now
rejects speculative image options just as creation does. Creation copies
canonical pixels into request-owned storage. Image views borrow that allocation
until the common request cleanup runs.

The independent CPU test links without native engine headers or a Mini
provider. It uses the Inkling processor and placeholder contract with a
different vocabulary and projection width. Small's separate vision build uses
the same input checks with its own pins, 4608-wide rows and session budgets.
The throughput and interactive Small builds remain text-only.
