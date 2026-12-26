/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision.h"
#include <stdio.h>
#include <stdlib.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "Small vision failure at %d\n", __LINE__);                             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static ifn_status ifn_fixture(void *ctx, const ifn_vision_request_image *image, float *out,
                              size_t bytes) {
    if (!ctx)
        return IFN_CANCELLED;
    if (bytes != 2 * 4608 * sizeof(float) || image->span.first != 1)
        return IFN_FORMAT;
    for (size_t i = 0; i < 4608; ++i) {
        out[i] = *(float *)ctx;
        out[4608 + i] = 1.01171875f;
    }
    return IFN_OK;
}

static void *ifn_no_memory(void *ctx, size_t bytes) {
    (void)ctx;
    (void)bytes;
    return NULL;
}

int main(void) {
    ifn_options a;
    IFN_CHECK(!ifn_options_resolve(NULL, &a));
    int32_t ids[] = {40, 200054, 200054, 41};
    float pixels[9600] = {0}, value = 1.00390625f;
    ifn_vision_request_image image = {pixels, 1, 2, 9600, {1, 2, 0}};
    ifn_small_vision owner = {0};
#define IFN_BEGIN ifn_small_vision_begin(&owner, ids, 4, &image, &a, ifn_fixture, &value)
    ids[3] = 200054;
    IFN_CHECK(IFN_BEGIN == IFN_INVALID_ARGUMENT);
    ids[3] = -1;
    IFN_CHECK(IFN_BEGIN == IFN_INVALID_ARGUMENT);
    ids[3] = 41;
    image.span.first = 0;
    IFN_CHECK(IFN_BEGIN == IFN_INVALID_ARGUMENT);
    image.span.first = 1;
    image.count--;
    IFN_CHECK(IFN_BEGIN == IFN_INVALID_ARGUMENT);
    image.count++;
    image.rows = SIZE_MAX;
    IFN_CHECK(IFN_BEGIN == IFN_LIMIT);
    image.rows = 1;
    pixels[9599] = NAN;
    IFN_CHECK(IFN_BEGIN == IFN_FORMAT);
    pixels[9599] = 0;
    value = INFINITY;
    IFN_CHECK(IFN_BEGIN == IFN_FORMAT && !owner.attachment);
    value = 1.00390625f;
    IFN_CHECK(ifn_small_vision_begin(&owner, ids, 4, &image, &a, ifn_fixture, NULL) ==
                  IFN_CANCELLED &&
              !owner.attachment);
    ifn_options fail = a;
    fail.allocate = ifn_no_memory;
    IFN_CHECK(ifn_small_vision_begin(&owner, ids, 4, &image, &fail, ifn_fixture, &value) ==
                  IFN_OUT_OF_MEMORY &&
              !owner.attachment);
    IFN_CHECK(IFN_BEGIN == IFN_OK);
    IFN_CHECK(IFN_BEGIN == IFN_INVALID_ARGUMENT);
    value = 42;
    ifn_small_frame *frames = calloc(4, sizeof *frames);
    IFN_CHECK(frames);
    IFN_CHECK(ifn_small_vision_apply(&owner, frames, 3) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(!ifn_small_vision_apply(&owner, frames, 4));
    IFN_CHECK(ifn_small_vision_apply(&owner, frames, 4) == IFN_FORMAT);
    for (size_t i = 0; i < 4608; ++i)
        IFN_CHECK(!frames[0].hidden[i] && !frames[3].hidden[i] && frames[1].hidden[i] == 1 &&
                  frames[2].hidden[i] == 1.015625f && !frames[1].normalized_blocks[0][i]);
    free(frames);
    a.release(a.context, owner.attachment);
    puts("Small singleton vision handoff passed");
    return 0;
}
