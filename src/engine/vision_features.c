/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_features.h"
#include <string.h>

ifn_status ifn_vision_bf16_features(float *data, size_t count) {
    if (!data || !count)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits, data + i, sizeof bits);
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return IFN_FORMAT;
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return IFN_FORMAT;
        memcpy(data + i, &bits, sizeof bits);
    }
    return IFN_OK;
}

struct ifn_vision_attachment {
    size_t image_count, width;

    struct {
        ifn_vision_span span;
        size_t offset, injected;
    } images[IFN_VISION_REQUEST_IMAGES];

    bool pending;
    float *features;
};

_Static_assert(sizeof(struct ifn_vision_attachment) % _Alignof(float) == 0,
               "image attachment tail must preserve float alignment");

_Static_assert(sizeof(struct ifn_vision_attachment) <= 256, "attachment exceeds request plan");

ifn_status ifn_vision_features_create(ifn_vision_geometry geometry,
                                      const ifn_vision_request_image *images, size_t count,
                                      const ifn_options *allocator, ifn_vision_encode_fn encode,
                                      void *context, struct ifn_vision_attachment **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!geometry.width || !images || !count || count > IFN_VISION_REQUEST_IMAGES || !allocator ||
        !allocator->allocate || !allocator->release || !encode)
        return IFN_INVALID_ARGUMENT;
    size_t cells = 0, end = 0, bytes, allocation;
    for (size_t i = 0; i < count; ++i) {
        const ifn_vision_request_image *image = &images[i];
        size_t rows;
        if (!image->span.count || image->span.image != i || image->span.first < end ||
            !ifn_size_mul(image->rows, image->cols, &rows) || rows != image->span.count)
            return IFN_INVALID_ARGUMENT;
        if (!ifn_size_add(image->span.first, rows, &end) || !ifn_size_add(cells, rows, &cells))
            return IFN_LIMIT;
    }
    if (!ifn_vision_feature_bytes(geometry, cells, sizeof(float), &bytes) ||
        !ifn_size_add(sizeof(struct ifn_vision_attachment), bytes, &allocation))
        return IFN_LIMIT;
    struct ifn_vision_attachment *a = allocator->allocate(allocator->context, allocation);
    if (!a)
        return IFN_OUT_OF_MEMORY;
    memset(a, 0, sizeof *a);
    a->features = (float *)(void *)(a + 1);
    a->image_count = count;
    a->width = geometry.width;
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        /* All slices are bounded by the checked sum above. */
        size_t elements = images[i].span.count * a->width;
        a->images[i].span = images[i].span;
        a->images[i].offset = offset;
        ifn_status rc = encode(context, &images[i], a->features + offset, elements * sizeof(float));
        if (rc) {
            allocator->release(allocator->context, a);
            return rc;
        }
        offset += elements;
    }
    *out = a;
    return IFN_OK;
}

ifn_status ifn_vision_features_apply(struct ifn_vision_attachment *a, ifn_vision_geometry geometry,
                                     size_t first, size_t rows, ifn_vision_copy_fn copy,
                                     void *context) {
    if (!a || !rows || !copy || geometry.width != a->width)
        return IFN_INVALID_ARGUMENT;
    size_t extent;
    if (!ifn_vision_feature_bytes(geometry, rows, sizeof(float), &extent))
        return IFN_LIMIT;
    for (size_t i = 0; i < a->image_count; ++i) {
        ifn_vision_span span = a->images[i].span;
        size_t block, image, count;
        ifn_status rc = ifn_vision_span_overlap(span, first, rows, &block, &image, &count);
        if (rc)
            return rc;
        if (!count)
            continue;
        size_t injected = a->images[i].injected;
        if (image != injected || injected > span.count || count > span.count - injected)
            return IFN_FORMAT;
        a->pending = true;
        rc = copy(context, block * a->width, a->features + a->images[i].offset + image * a->width,
                  count * a->width * sizeof(float));
        if (rc)
            return rc;
        a->images[i].injected += count;
    }
    return IFN_OK;
}

bool ifn_vision_features_complete(const struct ifn_vision_attachment *a) {
    if (a)
        for (size_t i = 0; i < a->image_count; ++i)
            if (a->images[i].injected != a->images[i].span.count)
                return false;
    return true;
}

bool ifn_vision_features_pending(const struct ifn_vision_attachment *a) {
    return a && a->pending;
}
