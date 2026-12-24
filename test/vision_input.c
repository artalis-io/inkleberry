/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_input.h"
#include "mini_vision.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision line %d: %s\n", __LINE__, #x);                                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int ifn_vision_test_plan(void) {
    unsigned char dummy = 0;
    const size_t cases[][4] = {{1, 1, 1, 5},
                               {40, 40, 1, 5},
                               {41, 41, 4, 17},
                               {1920, 1080, 1296, 5185},
                               {3840, 2160, 5184, 20737}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        ifn_vision_pixels p = {&dummy, SIZE_MAX, cases[i][0], cases[i][1], cases[i][0] * 3, 3};
        ifn_vision_plan v;
        IFN_CHECK(ifn_vision_plan_pixels(&p, SIZE_MAX, &v) == IFN_OK);
        IFN_CHECK(v.tokens == cases[i][2] && v.positions == cases[i][3]);
        IFN_CHECK(v.pixel_bytes == v.tokens * 19200 && v.bf16_bytes == v.tokens * 9600);
        size_t features;
        IFN_CHECK(ifn_vision_feature_bytes(IFN_MINI_VISION_GEOMETRY, v.tokens, 2, &features) &&
                  features == v.tokens * 4608);
        ifn_vision_plan unchanged = v;
        IFN_CHECK(ifn_vision_plan_pixels(&p, v.tokens - 1, &v) != IFN_OK);
        IFN_CHECK(memcmp(&unchanged, &v, sizeof(v)) == 0);
    }
    ifn_vision_pixels p = {&dummy, 3, 1, 1, 3, 3};
    ifn_vision_plan v;
    IFN_CHECK(ifn_vision_plan_pixels(&p, 1, &v) == IFN_OK);
    p.bytes = 2;
    IFN_CHECK(ifn_vision_plan_pixels(&p, 1, &v) == IFN_INVALID_ARGUMENT);
    p.bytes = SIZE_MAX;
    p.width = SIZE_MAX;
    IFN_CHECK(ifn_vision_plan_pixels(&p, SIZE_MAX, &v) == IFN_LIMIT);
    p.width = 1;
    p.height = SIZE_MAX;
    p.stride = SIZE_MAX;
    IFN_CHECK(ifn_vision_plan_pixels(&p, SIZE_MAX, &v) == IFN_LIMIT);
    p.height = 1;
    p.stride = 2;
    IFN_CHECK(ifn_vision_plan_pixels(&p, 1, &v) == IFN_INVALID_ARGUMENT);
    return 0;
}

static int ifn_vision_test_pixels(void) {
    /* Explicit colors, padding distinct from black, guard values and short final
     * stride extent. No image library or model dependency in CPU regressions. */
    unsigned char rgb[] = {0, 127, 255, 99, 255, 128, 0};
    ifn_vision_pixels p = {rgb, sizeof(rgb), 1, 2, 4, 3};
    float out[4801];
    for (size_t i = 0; i < 4801; ++i)
        out[i] = 42;
    IFN_CHECK(ifn_vision_preprocess(&p, 1, out, 4799) == IFN_BUFFER_TOO_SMALL);
    IFN_CHECK(out[0] == 42 && out[4799] == 42);
    IFN_CHECK(ifn_vision_preprocess(&p, 1, out, 4800) == IFN_OK);
    IFN_CHECK(out[0] == -1 && out[2] == 1 && out[1] == -0.5f / 127.5f);
    IFN_CHECK(out[3] == -128.5f / 127.5f && out[3] < -1);
    IFN_CHECK(out[120] == 1 && out[121] == 0.5f / 127.5f && out[122] == -1);
    IFN_CHECK(out[4800] == 42);
    unsigned char rgba[9 * 9 * 4];
    memset(rgba, 0, sizeof(rgba));
    p = (ifn_vision_pixels){rgba, sizeof(rgba), 9, 9, 36, 4};
    IFN_CHECK(ifn_vision_preprocess(&p, 1, out, 4800) == IFN_OK);
    IFN_CHECK(out[0] == (204.0f - 127.5f) / 127.5f);
    IFN_CHECK(out[8 * 3] == (153.0f - 127.5f) / 127.5f);
    IFN_CHECK(out[8 * 120 + 8 * 3] == out[0]);
    rgba[0] = 255;
    rgba[1] = 0;
    rgba[2] = 127;
    rgba[3] = 128;
    IFN_CHECK(ifn_vision_preprocess(&p, 1, out, 4800) == IFN_OK);
    IFN_CHECK(out[0] == (230.0f - 127.5f) / 127.5f);
    IFN_CHECK(out[1] == (102.0f - 127.5f) / 127.5f);
    IFN_CHECK(out[2] == (165.0f - 127.5f) / 127.5f);
    /* Multi-cell raster order: four differently colored 40x40 quadrants. */
    unsigned char *large = malloc(41 * 41 * 3);
    float *cells = malloc(4 * 4800 * sizeof(float));
    IFN_CHECK(large && cells);
    for (size_t y = 0; y < 41; ++y)
        for (size_t x = 0; x < 41; ++x)
            memset(large + (y * 41 + x) * 3, (int)(40 * (y / 40 * 2 + x / 40)), 3);
    p = (ifn_vision_pixels){large, 41 * 41 * 3, 41, 41, 123, 3};
    IFN_CHECK(ifn_vision_preprocess(&p, 4, cells, 4 * 4800) == IFN_OK);
    for (size_t i = 0; i < 4; ++i)
        IFN_CHECK(cells[i * 4800] == ((float)(i * 40) - 127.5f) / 127.5f);
    IFN_CHECK(cells[3 * 4800 + 3] == -128.5f / 127.5f);
    free(large);
    free(cells);
    return 0;
}

static int ifn_vision_test_spans(void) {
    int32_t tokens[] = {1, IFN_VISION_PLACEHOLDER, IFN_VISION_PLACEHOLDER, 2,
                        IFN_VISION_PLACEHOLDER};
    size_t sizes[] = {2, 1};
    ifn_vision_span spans[] = {{1, 2, 0}, {4, 1, 1}};
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_OK);
    tokens[0] = IFN_VISION_PLACEHOLDER;
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_INVALID_ARGUMENT);
    tokens[0] = 1;
    tokens[2] = 2;
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_INVALID_ARGUMENT);
    tokens[2] = IFN_VISION_PLACEHOLDER;
    spans[1].first = 2;
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_INVALID_ARGUMENT);
    spans[1].first = 4;
    spans[1].image = 0;
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_INVALID_ARGUMENT);
    spans[1].image = 1;
    spans[1].count = SIZE_MAX;
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, spans, 2, sizes, 2) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_validate_spans(tokens, 5, NULL, 0, NULL, 0) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_vision_validate_spans(NULL, 0, NULL, 0, NULL, 0) == IFN_OK);
    /* Spans crossing every offset of 8-token chunks plus scalar prompt tails,
     * including final prompt position. Each feature row appears exactly once. */
    for (size_t start = 0; start < 17; ++start)
        for (size_t length = 1; length < 20; ++length) {
            size_t prompt = start + length, seen = 0;
            ifn_vision_span s = {start, length, 0};
            for (size_t at = 0; at < prompt;) {
                size_t n = prompt - at >= 8 ? 8 : 1, bo, io, count;
                IFN_CHECK(ifn_vision_span_overlap(s, at, n, &bo, &io, &count) == IFN_OK);
                IFN_CHECK(bo + count <= n);
                if (count) {
                    IFN_CHECK(io == seen && at + bo == start + seen);
                    seen += count;
                }
                at += n;
            }
            IFN_CHECK(seen == length);
        }
    size_t a = 42, b = 43, c = 44;
    IFN_CHECK(ifn_vision_span_overlap((ifn_vision_span){SIZE_MAX, 1, 0}, 0, 8, &a, &b, &c) ==
              IFN_LIMIT);
    IFN_CHECK(a == 42 && b == 43 && c == 44);
    return 0;
}

int main(void) {
    if (ifn_vision_test_plan() || ifn_vision_test_pixels() || ifn_vision_test_spans())
        return 1;
    puts("vision V0 CPU contract: passed");
    return 0;
}
