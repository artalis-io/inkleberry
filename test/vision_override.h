/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Test-only image attachment. No production forward/embedding override. */
#ifndef IFN_TEST_VISION_OVERRIDE_H
#define IFN_TEST_VISION_OVERRIDE_H
#include "vision_input.h"
#include <math.h>
#include <string.h>

typedef int (*ifn_vision_test_copy)(void *, const void *, size_t);

typedef struct {
    ifn_vision_span span;
    float features[4 * 2304];
    size_t injected;
    unsigned paths;
} ifn_vision_test_attachment;

static ifn_status ifn_vision_test_inject(ifn_vision_test_attachment *a, size_t position,
                                         size_t batch, float *device, ifn_vision_test_copy copy) {
    size_t block, image, count;
    if (!a || !device || !copy || !batch || batch > 2048 || !a->span.count || a->span.count > 4)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_vision_span_overlap(a->span, position, batch, &block, &image, &count);
    if (status != IFN_OK || !count)
        return status;
    if (image > a->span.count || count > a->span.count - image || image != a->injected)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = image * 2304; i < (image + count) * 2304; ++i)
        if (!isfinite(a->features[i]))
            return IFN_FORMAT;
    if (copy(device + block * 2304, a->features + image * 2304, count * 2304 * sizeof(float)))
        return IFN_GPU_ERROR;
    a->injected += count;
    a->paths |= batch > 8 ? 1u : batch > 1 ? 2u : 4u;
    return IFN_OK;
}
#endif
