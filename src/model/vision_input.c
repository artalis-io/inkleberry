/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_input.h"
#include "inkling_geometry.h"
#include "internal.h"
#include <string.h>

ifn_status ifn_vision_plan_pixels(const ifn_vision_pixels *p, size_t max_tokens,
                                  ifn_vision_plan *out) {
    if (!p || !out || !p->data || !p->width || !p->height || !max_tokens ||
        (p->channels != 3 && p->channels != 4))
        return IFN_INVALID_ARGUMENT;
    ifn_vision_plan v = {0};
    size_t row_bytes, preceding;
    if (!ifn_size_mul(p->width, p->channels, &row_bytes) ||
        !ifn_size_mul(p->height - 1, p->stride, &preceding) ||
        !ifn_size_add(preceding, row_bytes, &v.input_extent))
        return IFN_LIMIT;
    if (p->stride < row_bytes || p->bytes < v.input_extent)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_plan dimensions = {0};
    ifn_status rc = ifn_vision_plan_dimensions(p->width, p->height, max_tokens, &dimensions);
    if (rc)
        return rc;
    dimensions.input_extent = v.input_extent;
    v = dimensions;
    *out = v;
    return IFN_OK;
}

ifn_status ifn_vision_plan_dimensions(size_t width, size_t height, size_t max_tokens,
                                      ifn_vision_plan *out) {
    if (!width || !height || !max_tokens || !out)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_plan v = {0};
    v.rows = height / IFN_VISION_CELL + (height % IFN_VISION_CELL != 0);
    v.cols = width / IFN_VISION_CELL + (width % IFN_VISION_CELL != 0);
    if (!ifn_size_mul(v.rows, v.cols, &v.tokens) || v.tokens > max_tokens ||
        !ifn_size_mul(v.tokens, 4, &v.positions) || !ifn_size_add(v.positions, 1, &v.positions) ||
        !ifn_size_mul(v.tokens, 40 * 40 * 3, &v.floats) ||
        !ifn_size_mul(v.floats, sizeof(float), &v.pixel_bytes) ||
        !ifn_size_mul(v.floats, 2, &v.bf16_bytes) ||
        !ifn_size_mul(v.tokens, IFN_INKLING_HIDDEN * 2, &v.feature_bytes))
        return IFN_LIMIT;
    *out = v;
    return IFN_OK;
}

ifn_status ifn_vision_preprocess(const ifn_vision_pixels *p, size_t max_tokens, float *out,
                                 size_t capacity) {
    ifn_vision_plan v;
    ifn_status status = ifn_vision_plan_pixels(p, max_tokens, &v);
    if (status != IFN_OK)
        return status;
    if (!out)
        return IFN_INVALID_ARGUMENT;
    if (capacity < v.floats)
        return IFN_BUFFER_TOO_SMALL;
    size_t i = 0;
    for (size_t row = 0; row < v.rows; ++row)
        for (size_t col = 0; col < v.cols; ++col)
            for (size_t dy = 0; dy < 40; ++dy)
                for (size_t dx = 0; dx < 40; ++dx) {
                    size_t y = row * 40 + dy, x = col * 40 + dx;
                    for (unsigned c = 0; c < 3; ++c) {
                        float value = -1.0f;
                        if (y < p->height && x < p->width) {
                            const unsigned char *pixel = p->data + y * p->stride + x * p->channels;
                            unsigned channel = pixel[c];
                            if (p->channels == 4) {
                                unsigned a = pixel[3];
                                unsigned bg = ((x / 8 + y / 8) % 2 == 0) ? 204 : 153;
                                channel = (channel * a + bg * (255 - a) + 127) / 255;
                            }
                            value = (float)channel;
                        }
                        out[i++] = (value - 127.5f) / 127.5f;
                    }
                }
    return IFN_OK;
}

ifn_status ifn_vision_validate_spans(const int32_t *tokens, size_t n, const ifn_vision_span *spans,
                                     size_t ns, const size_t *image_tokens, size_t ni) {
    if ((n && !tokens) || (ns && !spans) || (ni && !image_tokens) || ns != ni ||
        n > SIZE_MAX / sizeof(*tokens) || ns > SIZE_MAX / sizeof(*spans) ||
        ni > SIZE_MAX / sizeof(*image_tokens))
        return IFN_INVALID_ARGUMENT;
    size_t previous = 0;
    for (size_t j = 0; j < ns; ++j) {
        const ifn_vision_span *s = &spans[j];
        if (s->image >= ni || !s->count || s->first < previous || s->first > n ||
            s->count > n - s->first || s->count != image_tokens[s->image])
            return IFN_INVALID_ARGUMENT;
        for (size_t k = 0; k < j; ++k)
            if (spans[k].image == s->image)
                return IFN_INVALID_ARGUMENT;
        previous = s->first + s->count;
    }
    size_t j = 0;
    for (size_t i = 0; i < n; ++i) {
        while (j < ns && i >= spans[j].first + spans[j].count)
            ++j;
        bool covered = j < ns && i >= spans[j].first;
        if ((tokens[i] == IFN_VISION_PLACEHOLDER) != covered)
            return IFN_INVALID_ARGUMENT;
    }
    return IFN_OK;
}

ifn_status ifn_vision_span_overlap(ifn_vision_span s, size_t first, size_t n, size_t *block_offset,
                                   size_t *image_offset, size_t *count) {
    size_t end, block_end;
    if (!block_offset || !image_offset || !count || !s.count)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_size_add(s.first, s.count, &end) || !ifn_size_add(first, n, &block_end))
        return IFN_LIMIT;
    size_t begin = s.first > first ? s.first : first;
    size_t finish = end < block_end ? end : block_end;
    *block_offset = finish > begin ? begin - first : 0;
    *image_offset = finish > begin ? begin - s.first : 0;
    *count = finish > begin ? finish - begin : 0;
    return IFN_OK;
}
