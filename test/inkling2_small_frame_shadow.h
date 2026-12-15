/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Included only by the standalone Small text probe. */
#include <stdio.h>

int ifn_small_cuda_frame_probe(int, int, const ifn_small_frame *, const float *,
                               const uint8_t *const *, float *);

__attribute__((visibility("default"))) int
ifn_small_frame_shadow(size_t index, const uint8_t *const *weights,
                       const ifn_small_frame *frames, size_t count, const float *attention) {
    if (!weights || !frames || index >= IFN_SMALL_LAYERS || !count || count > IFN_SMALL_PROMPT_ROWS)
        return 1;
    const size_t width = IFN_SMALL_WIDTH;
    const size_t stride = width * count;
    const size_t branches = attention ? 2 + (index % IFN_SMALL_BLOCK == 0) : weights[12] ? 3 : 1;
    float *output = malloc(branches * stride * sizeof(float));
    if (!output)
        return 1;
    int status = ifn_small_cuda_frame_probe((int)index, (int)count, frames, attention, weights, output);
    for (size_t r = 0; !status && r < count; ++r) {
        float expected[3 * IFN_SMALL_WIDTH];
        if (attention) {
            ifn_small_frame frame = frames[r];
            memcpy(expected + width, attention + r * width, width * sizeof(float));
            status = ifn_small_mlp_input(weights, index, &frame, expected + width, expected);
            if (branches == 3)
                memcpy(expected + 2 * width, frame.normalized_blocks[index / IFN_SMALL_BLOCK],
                       width * sizeof(float));
        } else {
            status = ifn_small_attention_inputs(weights, index, frames + r, expected, width);
        }
        for (size_t b = 0; !status && b < branches; ++b) {
            const float *actual = output + b * stride + r * width;
            const float *want = expected + b * width;
            if (memcmp(actual, want, width * sizeof(float))) {
                size_t d = 0;
                while (d < width && !memcmp(actual + d, want + d, sizeof(float)))
                    ++d;
                if (d < width)
                    fprintf(stderr, "Frame drift layer=%zu mlp=%d row=%zu output=%zu channel=%zu cpu=%a gpu=%a\n",
                            index, attention != NULL, r, b, d, want[d], actual[d]);
                status = 1;
            }
        }
    }
    free(output);
    return status;
}
