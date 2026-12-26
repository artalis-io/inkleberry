/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_features.h"
#include <stdio.h>
#include <string.h>

#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "feature handoff failed at %d\n", __LINE__);                           \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static ifn_status ifn_fixture_encode(void *ctx, const ifn_vision_request_image *image, float *out,
                                     size_t bytes) {
    if (image->span.image == *(size_t *)ctx)
        return IFN_CANCELLED;
    if (bytes != image->span.count * 4608 * sizeof(float))
        return IFN_FORMAT;
    for (size_t i = 0; i < bytes / sizeof(float); i++)
        out[i] = (float)(1 + i + image->span.image * 10000);
    return IFN_OK;
}

static ifn_status ifn_fixture_copy(void *ctx, size_t offset, const float *source, size_t bytes) {
    if (!ctx)
        return IFN_GPU_ERROR;
    if (offset > 3 * 4608 || bytes > (3 * 4608 - offset) * sizeof(float))
        return IFN_LIMIT;
    memcpy((float *)ctx + offset, source, bytes);
    return IFN_OK;
}

int main(void) {
    ifn_options allocator;
    IFN_CHECK(ifn_options_resolve(NULL, &allocator) == IFN_OK);
    const ifn_vision_request_image images[] = {{NULL, 1, 2, 0, {1, 2, 0}},
                                               {NULL, 1, 1, 0, {4, 1, 1}}};
    const ifn_vision_geometry wide = {4608}, other = {2304}, huge = {SIZE_MAX};
    struct ifn_vision_attachment *a = NULL;
    size_t cancel = 1;
    IFN_CHECK(ifn_vision_features_create(huge, images, 2, &allocator, ifn_fixture_encode, &cancel,
                                         &a) == IFN_LIMIT &&
              !a);
    IFN_CHECK(ifn_vision_features_create(wide, images, 2, &allocator, ifn_fixture_encode, &cancel,
                                         &a) == IFN_CANCELLED &&
              !a);
    cancel = 2;
    IFN_CHECK(ifn_vision_features_create(wide, images, 2, &allocator, ifn_fixture_encode, &cancel,
                                         &a) == IFN_OK &&
              a);
    float block[3 * 4608] = {0};
    IFN_CHECK(ifn_vision_features_apply(a, other, 0, 2, ifn_fixture_copy, block) ==
              IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_features_apply(a, wide, 2, 2, ifn_fixture_copy, block) == IFN_FORMAT);
    IFN_CHECK(!ifn_vision_features_pending(a));
    IFN_CHECK(ifn_vision_features_apply(a, wide, 0, 2, ifn_fixture_copy, block) == IFN_OK);
    IFN_CHECK(ifn_vision_features_pending(a) && !ifn_vision_features_complete(a));
    IFN_CHECK(block[0] == 0 && block[4608] == 1 && block[9215] == 4608);
    memset(block, 0, sizeof block);
    IFN_CHECK(ifn_vision_features_apply(a, wide, 2, 3, ifn_fixture_copy, block) == IFN_OK);
    IFN_CHECK(block[0] == 4609 && block[4607] == 9216 && block[4608] == 0 && block[9216] == 10001 &&
              block[13823] == 14608 && ifn_vision_features_complete(a));
    IFN_CHECK(ifn_vision_features_apply(a, wide, 2, 3, ifn_fixture_copy, block) == IFN_FORMAT);
    allocator.release(allocator.context, a);
    IFN_CHECK(ifn_vision_features_create(wide, images, 2, &allocator, ifn_fixture_encode, &cancel,
                                         &a) == IFN_OK);
    IFN_CHECK(ifn_vision_features_apply(a, wide, 0, 2, ifn_fixture_copy, NULL) == IFN_GPU_ERROR &&
              ifn_vision_features_pending(a) && !ifn_vision_features_complete(a));
    allocator.release(allocator.context, a);
    puts("Wide feature rows, split spans, rollback, failed writes and exactly-once placement "
         "passed");
    return 0;
}
