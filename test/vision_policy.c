/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_vision_input.h"
#include <stdio.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision policy failed at %d\n", __LINE__);                             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main(void) {
    ifn_infer_vision_policy policy = {{4608}, 1, 1, 6, 300000, true};
    ifn_infer_request request = {0};
    IFN_CHECK(ifn_options_resolve(NULL, &request.allocator) == IFN_OK);
    int32_t tokens[] = {IFN_VISION_PLACEHOLDER, 299999};
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = 2;
    ifn_infer_image_v1 image;
    IFN_INFER_INIT(image);
    image.width = image.height = 1;
    image.row_stride = 3;
    image.pixel_format = IFN_INFER_IMAGE_RGB8;
    image.pixels = (ifn_infer_bytes){(const void *)(uintptr_t)1, 3};
    ifn_infer_image_span_v1 span;
    IFN_INFER_INIT(span);
    span.token_count = 1;
    ifn_infer_image_input_v1 payload;
    IFN_INFER_INIT(payload);
    payload.images = (ifn_infer_array){&image, 1, sizeof image, 0};
    payload.spans = (ifn_infer_array){&span, 1, sizeof span, 0};
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_INFER_EXT_IMAGE_INPUT;
    ext.version = 1;
    ext.payload = &payload;
    ext.payload_bytes = sizeof payload;
    ifn_infer_request_config_v1 config;
    IFN_INFER_INIT(config);
    config.output_kind = IFN_OUTPUT_RAW_TOKENS;
    config.max_output_tokens = 4;
    config.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    ifn_infer_vision_plan_v1 plan;
    IFN_INFER_INIT(plan);
    IFN_CHECK(ifn_infer_vision_measure(&policy, &in, &config, &plan) == IFN_OK &&
              plan.additional_owned_host_bytes == (4800 + 4608) * sizeof(float) + 256);
    ifn_vision_request_image views[IFN_VISION_REQUEST_IMAGES];
    size_t count = 0;
    policy.enabled = false;
    IFN_CHECK(ifn_infer_vision_measure(&policy, &in, &config, &plan) == IFN_UNSUPPORTED);
    IFN_CHECK(ifn_infer_vision_attach(&policy, &request, &in, &config, views, &count, NULL) ==
                  IFN_UNSUPPORTED &&
              !request.input_storage && !count);
    policy.enabled = true;
    policy.geometry.width = SIZE_MAX;
    IFN_CHECK(ifn_infer_vision_measure(&policy, &in, &config, &plan) == IFN_LIMIT);
    IFN_CHECK(ifn_infer_vision_attach(&policy, &request, &in, &config, views, &count, NULL) ==
                  IFN_LIMIT &&
              !request.input_storage && !count);
    policy.geometry.width = 4608;
    tokens[1]++;
    IFN_CHECK(ifn_infer_vision_measure(&policy, &in, &config, &plan) == IFN_INVALID_ARGUMENT);
    tokens[1]--;
    config.max_output_tokens++;
    IFN_CHECK(ifn_infer_vision_measure(&policy, &in, &config, &plan) == IFN_INFER_CONTEXT_LIMIT);
    config.max_output_tokens--;
    unsigned char rgb[] = {255, 0, 0};
    image.pixels.data = rgb;
    IFN_CHECK(ifn_infer_vision_attach(&policy, &request, &in, &config, views, &count, NULL) ==
                  IFN_OK &&
              count == 1 && views[0].count == 4800 && views[0].pixels == request.input_storage);
    float first = views[0].pixels[0];
    memset(rgb, 0, sizeof rgb);
    IFN_CHECK(views[0].pixels[0] == first && first > 0);
    ifn_infer_free(&request.allocator, request.input_storage);
    puts("Independent vision policy: width, vocabulary, limits and owned pixels passed");
    return 0;
}
