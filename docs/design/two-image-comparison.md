# Two-image screenshot comparison

A caller can present a before screenshot and an after screenshot in one
request and ask what changed. The first release accepts at most two images and
a total of 512 image cells. It uses the same FP32 encoder, eager decoder and
one GPU executor as single-image serving. For a balanced pair, each image can
be 640×640 or 1280×320 (256 cells). Uneven splits are allowed. A single image
in this mode can still use all 512 cells.

## Serving contract

Set `INKLEBERRY_SERVE_VISION=1` and use the explicit
`INKLEBERRY_SERVE_VISION_HISTORY=compare` policy on an isolated serving
instance. Existing strict and latest policies retain their behavior. A compare
instance accepts one or two inline PNG/JPEG images. The first supported
comparison request is a single user message with ordered text and image parts:
text “Image A (before)”, image A, text “Image B (after)”, image B, then the
question. Labels travel as normal user text. The adapter never inserts a label,
sorts images, resizes pixels, or drops one from a comparison request. A third
image or a pair exceeding 512 cells fails before provider execution.

`/tokenize`, JSON and SSE use the same rendered input. Request size and context
limits remain in force. Count probes both images but does not expand pixels.
Keep the ordinary Pi compaction extension in its current one-image mode.
An initial comparison client can send the ordered parts directly to the
standalone listener. A future intentional comparison option in Pi must bypass
latest-only compaction for that request and preserve both roles and labels.

## Provider and ownership

The public image request already contains strided image and span arrays.
The model options already expose `max_images`, and the session reports the
effective count. Keep the existing record sizes and ABI. Extend the accepted
value of `max_images` to two, with the default staying one. An older backend
will reject the new model option and never start in compare mode. The same
`max_image_tokens` field bounds the aggregate rather than the individual
image when two are configured. Count both cell grids before canonical pixel
allocation and use the existing span validator for order, coverage, unique
indices and matching cell counts.

Use two bounded descriptors and one request-owned canonical pixel allocation.
Normalize descriptors to prompt span order while respecting each span's
explicit image index. Encode each descriptor serially through the existing
prepared encoder. Copy and round each projected feature slice before the
encoder reuses its output buffer. Publish one attachment only after both
encodes and reads succeed. The host feature allocation holds the aggregate
cell count, with a prefix offset and an injected count for each span. A decoder
chunk can intersect both spans and issues one copy per nonempty intersection.
The attachment retires once after all issued transfers complete. If a copy or
drain leaves completion uncertain, retain its source under the existing
poisoned-session close path.

Use the current allocator and charging rules for canonical pixels and features.
Two independent codec arenas are an additional host cost. Charge both arenas
and both compressed copies before admission, within the existing envelope and
retained-job limits. The encoder's reusable device reservation need not double.
No numerical kernel, quantization profile, transport or scheduling policy
changes are required. The single-image path uses the same one-descriptor
schedule and keeps existing text and single-image goldens.

## Qualification gates

1. **Provider and ownership.** Exercise unequal grids, reversed image indices,
   both spans within one decoder chunk, separate chunks, the second span
   ending at the prompt boundary, and partial overlap across chunks. Exercise
   length, duplicate, overlap, stray-placeholder, aggregate-budget, and
   second-image allocation failures. Cancel during the second encode and
   during partial injection. Require a clean next text request. Exercise copy
   failure and a failed drain with both feature slices still live.
2. **Pinned reference.** Render two labeled inline images with the checkpoint
   template. Replace each placeholder independently by that image's cell
   count. Check exact rendered token IDs and teacher-forced decoder states
   and logits. Compare projected slices against two independent encoder
   runs. Swap the two images at fixed prompt positions and require the
   corresponding feature slices to swap.
3. **Packaged RTX.** Use two 256-cell before/after screenshots with a planted
   change (for example a status label switching from Ready to Blocked).
   Ask which image contains each label, swap the image order but keep the
   labels fixed, and require the answers to reverse. Run one-image and
   text-only regressions on the same worker. Verify usage against the
   pinned token count and JSON/SSE equivalence.
4. **Interactive latency.** Interleave the paired 256+256-cell workload with
   one 512-cell image and an equivalent output budget. Use at least five
   repetitions per arm, queue an identical text probe after each image job
   becomes active, and report queue time, first native output and early
   disconnect to retirement. Record whether the disconnect happens during
   the first or second encode in the instrumented run. The existing 683 ms
   packaged text-queue median is historical context. The decision uses the
   same-run comparison.

The prefill change is the reason to land native ownership and span tests before
opening the HTTP policy. Two images at the same cell budget may have different
encoder time because each has separate positions, attention and launch overhead.
