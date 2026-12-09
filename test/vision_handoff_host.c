/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_override.h"
#include <stdio.h>
#include <stdlib.h>
#define IFN_REQUIRE(x)                                                                             \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "handoff host:%d\n", __LINE__);                                        \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int ifn_vision_test_host_copy(void *to, const void *from, size_t bytes) {
    memcpy(to, from, bytes);
    return 0;
}

static int ifn_vision_test_failed_copy(void *to, const void *from, size_t bytes) {
    (void)to;
    (void)from;
    (void)bytes;
    return 1;
}

int main(void) {
    float *block = malloc(2048 * 2304 * sizeof(float));
    IFN_REQUIRE(block);
    for (size_t start = 0; start < 33; ++start) {
        ifn_vision_test_attachment a = {0};
        a.span = (ifn_vision_span){start, 4, 0};
        for (size_t i = 0; i < 4 * 2304; ++i)
            a.features[i] = (float)(i + 1);
        for (size_t at = 0; at < start + 4;) {
            size_t batch = start + 4 - at >= 8 ? 8 : 1;
            for (size_t i = 0; i < batch * 2304; ++i)
                block[i] = -7;
            IFN_REQUIRE(ifn_vision_test_inject(&a, at, batch, block, ifn_vision_test_host_copy) ==
                        IFN_OK);
            for (size_t row = 0; row < batch; ++row)
                for (size_t k = 0; k < 2304; ++k) {
                    size_t pos = at + row;
                    float expected =
                        pos >= start && pos < start + 4 ? a.features[(pos - start) * 2304 + k] : -7;
                    IFN_REQUIRE(block[row * 2304 + k] == expected);
                }
            at += batch;
        }
        IFN_REQUIRE(a.injected == 4);
    }
    for (unsigned which = 0; which < 2; ++which) {
        ifn_vision_test_attachment a = {0};
        a.span = (ifn_vision_span){which ? 2061 : 2047, 4, 0};
        for (size_t at = 0; at < 2065;) {
            size_t batch = at == 0 ? 2048 : 2065 - at >= 8 ? 8 : 1;
            IFN_REQUIRE(ifn_vision_test_inject(&a, at, batch, block, ifn_vision_test_host_copy) ==
                        IFN_OK);
            at += batch;
        }
        IFN_REQUIRE(a.injected == 4 && a.paths == (which ? 6u : 3u));
    }
    ifn_vision_test_attachment a = {0};
    a.span = (ifn_vision_span){0, 4, 0};
    IFN_REQUIRE(ifn_vision_test_inject(&a, 0, 1, block, ifn_vision_test_failed_copy) ==
                IFN_GPU_ERROR);
    IFN_REQUIRE(a.injected == 0 && a.paths == 0);
    IFN_REQUIRE(ifn_vision_test_inject(&a, 0, 1, block, ifn_vision_test_host_copy) == IFN_OK);
    IFN_REQUIRE(ifn_vision_test_inject(&a, 0, 1, block, ifn_vision_test_host_copy) ==
                IFN_INVALID_ARGUMENT);
    IFN_REQUIRE(a.injected == 1);
    a.injected = 0;
    a.features[0] = NAN;
    IFN_REQUIRE(ifn_vision_test_inject(&a, 0, 1, block, ifn_vision_test_host_copy) == IFN_FORMAT);
    IFN_REQUIRE(a.injected == 0);
    free(block);
    puts("Test-only feature placement, chunk/scalar paths and failed-copy accounting passed");
    return 0;
}
