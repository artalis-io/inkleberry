/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Opt-in Small long-prefill fixture. The checked build maintains a
 * separate host history for every row and compares at all three phases. */
struct ifn_small_frames;
int ifn_small_frames_create(struct ifn_small_frames **, int);
int ifn_small_frames_free(struct ifn_small_frames *);
#if defined(IFN_SMALL_DRAFT_256) || defined(IFN_SMALL_DRAFT_1024)
int ifn_small_frames_capture(struct ifn_small_frames *, int, int, int, ifn_small_frame *, float *);
#endif
int ifn_small_frames_run(struct ifn_small_frames *, int, int, int, const uint8_t *const *,
                         ifn_small_frame *, float *, int, bool);

#ifdef IFN_SMALL_DEVICE_ROWS
#ifdef IFN_SMALL_FRAME_CHECK
#error "Frame shadow comparisons require host rows"
#endif
float *ifn_small_frames_rows(struct ifn_small_frames *, int);
#endif

#ifdef IFN_SMALL_FRAME_CHECK
static const bool ifn_check_frames = true;
#else
static const bool ifn_check_frames = false;
#endif

__attribute__((visibility("default"))) int ifn_small_text_frame_mode(void) {
#ifdef IFN_SMALL_DEVICE_ROWS
    return 3;
#else
    return ifn_check_frames ? 2 : 1;
#endif
}

static ifn_status ifn_small_resident_window(ifn_small_text_lane *lane, size_t index,
        const uint8_t *const *weights, ifn_small_frame *frames, size_t count,
        size_t position, const ifn_small_projection_ops *ops, void *ctx) {
    const size_t width = IFN_SMALL_WIDTH, stride = count * width;
    const int offset = (int)(position - lane->position);
#ifdef IFN_SMALL_DEVICE_ROWS
    float *base = ifn_small_frames_rows(lane->resident, index);
    float *prepared = base;
#else
    float *base = lane->attention_rows;
    float *prepared = base + 3 * stride;
#endif
    if (ifn_small_frames_run(lane->resident, index, offset, count, weights, frames,
                             base, 0, ifn_check_frames))
        return IFN_FORMAT;
    if (ifn_check_frames) {
        for (size_t r = 0; r < count; ++r) {
            float expected[3 * IFN_SMALL_WIDTH];
            if (ifn_small_attention_inputs(weights, index, frames + r, expected, width))
                return IFN_FORMAT;
            for (size_t b = 0; b < (weights[12] ? 3u : 1u); ++b)
                if (memcmp(expected + b * width, base + b * stride + r * width,
                           width * sizeof(float)))
                    return IFN_FORMAT;
        }
    }
    for (size_t start = 0; start < count;) {
        const size_t rows = ifn_small_attention_chunk(count - start);
        const float *x = base + start * width;
        const size_t step = weights[12] ? stride : 0;
        const float *inputs[3] = {x, x + step, x + 2 * step};
        ifn_status status = ops->attention_rows(ctx, weights, inputs, index, position + start,
                                                prepared + start * width, rows);
        if (status)
            return status;
        start += rows;
    }
    if (ifn_check_frames) {
        for (size_t r = 0; r < count; ++r) {
            float residual[IFN_SMALL_WIDTH];
            memcpy(residual, prepared + r * width, sizeof residual);
            if (ifn_small_mlp_input(weights, index, frames + r, residual, base + r * width))
                return IFN_FORMAT;
            memcpy(frames[r].hidden, residual, sizeof residual);
        }
    }
    if (ifn_small_frames_run(lane->resident, index, offset, count, weights, frames,
                             prepared, 1, ifn_check_frames) ||
        (ifn_check_frames && memcmp(base, prepared, stride * sizeof(float))))
        return IFN_FORMAT;
    ifn_status status = lane->prompt_post(ctx, index, weights[22], weights[23], prepared,
                                          count, weights[21], position);
    if (status)
        return status;
    if (ifn_check_frames)
        for (size_t r = 0; r < count; ++r)
            for (size_t i = 0; i < width; ++i)
                frames[r].hidden[i] = prepared[r * width + i] + frames[r].hidden[i];
    if (ifn_small_frames_run(lane->resident, index, offset, count, weights, frames,
                             prepared, 2, ifn_check_frames))
        return IFN_FORMAT;
#if defined(IFN_SMALL_DRAFT_256) || defined(IFN_SMALL_DRAFT_1024)
    if (lane->taps && (index == IFN_SMALL_LAYERS - 1 ||
        (index % IFN_SMALL_BLOCK == IFN_SMALL_BLOCK - 2 && index < IFN_SMALL_LAYERS - IFN_SMALL_BLOCK)) &&
        ifn_small_frames_capture(lane->resident, index, offset, count, frames,
                                 lane->taps + position * IFN_SMALL_BLOCKS * width))
        return IFN_FORMAT;
#endif
    return IFN_OK;
}
