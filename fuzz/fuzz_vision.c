/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_input.h"
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const unsigned char *data, size_t size) {
    if (size < 8)
        return 0;
    ifn_vision_pixels p = {data + 8, size - 8, data[0], data[1], (size_t)data[2] * data[3],
                           data[4]};
    ifn_vision_plan plan;
    if (ifn_vision_plan_pixels(&p, 64, &plan) == IFN_OK) {
        float *output = malloc(plan.pixel_bytes);
        if (output) {
            (void)ifn_vision_preprocess(&p, 64, output, plan.floats);
            free(output);
        }
    }
    int32_t tokens[16];
    size_t counts[4];
    ifn_vision_span spans[4];
    for (size_t i = 0; i < 16; ++i)
        tokens[i] = (data[i % size] & 1) ? IFN_VISION_PLACEHOLDER : 1;
    for (size_t i = 0; i < 4; ++i) {
        counts[i] = data[i];
        spans[i] = (ifn_vision_span){data[i], data[(i + 1) % size], data[(i + 2) % size]};
    }
    (void)ifn_vision_validate_spans(tokens, data[5] % 17, spans, data[6] % 5, counts, data[7] % 5);
    size_t bo, io, count;
    (void)ifn_vision_span_overlap(spans[0], data[5], data[6], &bo, &io, &count);
    return 0;
}
