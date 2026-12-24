/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_VISION_INPUT_H
#define IFN_VISION_INPUT_H
#include "ifn_core.h"

/* Private V0 CPU contract. No codec, allocator, model enablement or public ABI.
 * Input is already oriented RGB8/RGBA8, top-left origin, positive byte stride.
 * Output is caller-owned FP32 [cells,40,40,3], non-overlapping with input.
 * Limits are explicit caller policy; no shipping image-token cap is selected. */
#define IFN_VISION_PLACEHOLDER 200054
#define IFN_VISION_CELL 40

typedef struct {
    const unsigned char *data;
    size_t bytes, width, height, stride;
    unsigned channels;
} ifn_vision_pixels;

typedef struct {
    size_t rows, cols, tokens, positions;
    size_t input_extent, floats, pixel_bytes, bf16_bytes;
} ifn_vision_plan;

typedef struct {
    size_t first, count, image;
} ifn_vision_span;

#define IFN_VISION_REQUEST_IMAGES 2u

typedef struct {
    const float *pixels;
    size_t rows, cols, count;
    ifn_vision_span span;
} ifn_vision_request_image;

/* On failure outputs remain unchanged. Byte totals describe named buffers only,
 * NOT total encoder/decoder VRAM, attention scratch or vendor workspace. */
/* Geometry-only planning shared with serving header probes. */
ifn_status ifn_vision_plan_dimensions(size_t, size_t, size_t, ifn_vision_plan *);
ifn_status ifn_vision_plan_pixels(const ifn_vision_pixels *, size_t max_tokens, ifn_vision_plan *);
ifn_status ifn_vision_preprocess(const ifn_vision_pixels *, size_t max_tokens, float *,
                                 size_t capacity);
/* Each image occurs exactly once, in sorted nonoverlapping spans of its planned
 * token count. Placeholder coverage is bidirectional over the entire prompt. */
ifn_status ifn_vision_validate_spans(const int32_t *, size_t token_count, const ifn_vision_span *,
                                     size_t span_count, const size_t *image_tokens,
                                     size_t image_count);
/* Checked overlap used to test prompt chunk/scalar-tail placement. Relative
 * offsets refer to the current block and to the image feature rows. */
ifn_status ifn_vision_span_overlap(ifn_vision_span, size_t block_first, size_t block_count,
                                   size_t *block_offset, size_t *image_offset, size_t *count);
#endif
