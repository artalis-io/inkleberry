# Native FP32 vision → decoder handoff (V2)

This private integration connects the qualified `inkling2-vision-fp32-v1` encoder
to the existing singleton decoder. Public provider and HTTP image input remain
unsupported. Text-only requests retain their execution profile, launch bodies,
and normalization. No text kernels, historical goldens or reference pins change.

## Ownership and arithmetic

`src/engine/engine_vision_session.h` declares the private single-image request.
The caller exclusively borrows a prepared FP32 encoder and canonical pixel buffer
to `ifn_session_generate_image` until return. The existing decoder execution lease
covers encoding, handoff, prefill and generation. The encoder must use the same
GPU. Graphs, prefix reuse, batching and speculative decoding are rejected; there
is no hidden scheduling policy or provider capability promotion.

The encoder synchronizes before reading its projected FP32 features. Features are
copied into one bounded session-allocator attachment, rounded **BF16, round to
nearest ties to even**, then represented as FP32 for the existing decoder. This
is an explicit conversion, not another embedding normalization. The initial
integration uses host staging, not device-only/zero-copy transfer. It favors
clear ownership and independently testable retirement over transfer tuning.

Both wide prefill and scalar/short forward apply the same checked override after
embedding normalization and before the first decoder block. Every placeholder
must be covered by the declared span; every covered token must be the canonical
placeholder. Each feature row is injected exactly once in order. Other tokens
retain their existing embeddings. The encoder and span must fit the explicitly
prepared capacity; the provisional image cap is not a serving latency guarantee.

The attachment remains alive until decoder stream completion, including after a
failed asynchronous copy. Uncertain completion poisons the session and retains
bytes for close retry; it never frees a potentially borrowed DMA source. Encoder
failure/cancellation does not publish an attachment. Long-lived resource policy
stays outside numerical kernels.

## Qualification contract

The frozen policy is `test/fixtures/vision-native-handoff-policy.json`:

- Native FP32 features versus the established test-only post-normalization replay
  of **identical rounded native features**: exact sampled embeddings, first-layer
  states, final norms, teacher-forced logits and greedy head.
- Spans crossing position 2,048 and ending at the final prompt position; 476
  capture vectors across seven cases, with strict completeness/finite checks.
- Pinned CPU FP32 projector features through the same decoder: separately reported
  sensitivity to differing BF16-rounded inputs, not an invented full-model HF
  parity gate. Prior mixed/quantized decoder differences remain documented.
- Existing text golden before/after image cases, three cancellation stages and
  three logo questions, on the same loaded model/session, without worker restart.
- Cancellation during encoding, partial-image prefill and decode, followed by
  normal cleanup and text recovery. Mock fault tests exercise retained attachment
  ownership across failed synchronization and retry.
- Three pinned official-template logo questions (name, headwear, water/road), with
  an output budget of 96 tokens and expected keywords fixed before GPU execution.

The comparator rejects incomplete receipts, missing captures/tasks, changed
prompts, invalid markers, nonfinite states and incomplete cleanup. Passing host
checks does not establish GPU results. See the dated qualification report when
available; bulk arrays, model weights and generated output stay outside Git.

## Reproduction

Use the pinned checkpoint/reference environment from
[FP32 encoder qualification](vision-encoder.md), with a new output directory for each run:

```sh
make -j8 CUDA_ARCH=120a .build/vision-native-handoff
"$REFERENCE_PYTHON" tools/vision_native_prompts.py \
  --transformers-source "$TRANSFORMERS_SOURCE" --checkpoint "$CHECKPOINT" \
  --v0 "$V0" --output "$NEW_PROMPTS"
mkdir "$NEW_NATIVE_OUTPUT"
INKLEBERRY_TEST_GPU_UUID="$RESERVED_RTX_UUID" \
  INKLEBERRY_TEST_TIMEOUT_SECONDS=1800 \
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  .build/vision-native-handoff "$CHECKPOINT" "$FP32_REF" \
  "$EXISTING_TEXT_GOLDEN" "$NEW_PROMPTS" "$NEW_NATIVE_OUTPUT"
"$REFERENCE_PYTHON" tools/compare_vision_native_handoff.py \
  --native "$NEW_NATIVE_OUTPUT" --checkpoint "$CHECKPOINT" \
  --transformers-source "$TRANSFORMERS_SOURCE" --prompts "$NEW_PROMPTS" \
  --output "$NEW_REPORT"
```

Run only on an explicitly reserved idle GPU. Use hsctl to pause/restore the
approved colocated service, verify its queue is empty first, and restore it in a
controller `finally` block even if qualification fails. Keep failed attempts.
Public codecs, payload admission, provider ownership and queued-text fairness
are later milestones; this private native test does not qualify those contracts.

## Executed evidence

See the [10 December native qualification](validation/vision-native-handoff-2026-12-10.md)
for exact replay, task results, cancellation/recovery, sanitizer evidence and
remaining public-integration gates.

## C22 feature ownership

The decoder-independent feature attachment owns a contiguous array of FP32
rows. A synchronous encoder callback writes each image in prompt order.
Mini performs its existing BF16 rounding at that boundary. The attachment
checks the consumer width, computes chunk overlaps and accounts for each
injected row once. The decoder owns the destination and stream. A failed
copy may have enqueued work, so Mini still drains before release and keeps
the attachment for close retry on an uncertain drain.

The CPU fixture uses a 4608-wide synthetic source with two images across a
chunk boundary. It exercises placement and rollback without loading a model.
