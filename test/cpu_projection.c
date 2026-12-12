/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/weights.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void ifn_test_bf16(void) {
    const uint8_t weights[] = {0x80, 0x3f, 0, 0xc0, 0x40, 0x40};
    const uint8_t malformed[] = {0x80, 0x7f};
    const float activation[] = {2, -3, 0.5f};
    float out;
    assert(ifn_cpu_bf16_dot(weights, sizeof weights, activation, 3, &out) == IFN_OK);
    assert(out == 9.5f);
    assert(ifn_cpu_bf16_dot(weights, 5, activation, 3, &out) == IFN_INVALID_ARGUMENT);
    assert(ifn_cpu_bf16_dot(malformed, 2, activation, 1, &out) == IFN_FORMAT);
    assert(out == 9.5f);
}

static void ifn_test_expert(void) {
    uint8_t weights[64];
    memset(weights, 0, sizeof weights);
    memset(weights + 48, 0x22, 16);
    const uint8_t scales[] = {0, 0, 0, 0, 0, 0, 0x38, 0x40};
    const uint8_t amax[] = {0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x40};
    ifn_cpu_expert_view view = {.weights = weights,
                                .scales = scales,
                                .amax = amax,
                                .weight_bytes = sizeof weights,
                                .scale_bytes = sizeof scales,
                                .amax_bytes = sizeof amax,
                                .experts = 2,
                                .rows = 2,
                                .columns = 32,
                                .denominator = 2,
                                .nvfp4 = true};
    float input[32];
    for (size_t i = 0; i < 32; ++i)
        input[i] = i < 16 ? 1.0f : -0.5f;
    float out;
    assert(ifn_cpu_expert_dot(&view, 0, 1, input, 32, &out) == IFN_OK && out == 0);
    assert(ifn_cpu_expert_dot(&view, 1, 1, input, 32, &out) == IFN_OK && out == 0);
    input[31] = 0;
    assert(ifn_cpu_expert_dot(&view, 1, 1, input, 32, &out) == IFN_OK && out == 2);
    assert(ifn_cpu_expert_dot(&view, 2, 0, input, 32, &out) == IFN_INVALID_ARGUMENT);
    assert(ifn_cpu_expert_dot(&view, 1, 2, input, 32, &out) == IFN_INVALID_ARGUMENT);
    assert(ifn_cpu_expert_dot(&view, 1, 1, input, 31, &out) == IFN_INVALID_ARGUMENT);
    view.weight_bytes--;
    assert(ifn_cpu_expert_dot(&view, 1, 1, input, 32, &out) == IFN_FORMAT);
    assert(out == 2);

    memset(weights, 0x38, sizeof weights);
    const uint8_t mx_scales[] = {127, 128};
    view = (ifn_cpu_expert_view){.weights = weights,
                                 .scales = mx_scales,
                                 .weight_bytes = sizeof weights,
                                 .scale_bytes = sizeof mx_scales,
                                 .experts = 1,
                                 .rows = 2,
                                 .columns = 32};
    assert(ifn_cpu_expert_dot(&view, 0, 1, input, 32, &out) == IFN_OK && out == 17);
    input[31] = NAN;
    assert(ifn_cpu_expert_dot(&view, 0, 1, input, 32, &out) == IFN_FORMAT && out == 17);
}

/* Optional real-checkpoint evidence. The driver prints exact binary32 values,
 * so an independent checker can compare logical row order and evaluation. */
static void ifn_test_checkpoint(const char *file) {
    ifn_inkling_checkpoint *checkpoint = NULL;
    assert(ifn_inkling_checkpoint_open(file, NULL, NULL, &checkpoint) == IFN_OK);
    const unsigned layers[] = {0, 19, 20, 23};
    for (size_t i = 0; i < sizeof layers / sizeof layers[0]; ++i) {
        for (unsigned bank = IFN_CPU_EXPERT_W13; bank <= IFN_CPU_EXPERT_W2; ++bank) {
            ifn_cpu_expert_view view;
            assert(ifn_cpu_expert_bind(checkpoint, layers[i], (ifn_cpu_expert_bank)bank, &view) ==
                   IFN_OK);
            assert(view.columns <= 2304);
            float input[2304];
            for (size_t j = 0; j < view.columns; ++j)
                input[j] = (float)((int)(j % 17) - 8) * (1.0f / 16);
            const size_t experts[] = {0, view.experts - 1};
            const size_t rows[] = {0, view.rows - 1};
            for (size_t j = 0; j < 2; ++j) {
                for (size_t k = 0; k < 2; ++k) {
                    float out;
                    assert(ifn_cpu_expert_dot(&view, experts[j], rows[k], input, view.columns,
                                              &out) == IFN_OK);
                    uint32_t bits;
                    memcpy(&bits, &out, sizeof bits);
                    printf("%u %u %zu %zu %08lx\n", layers[i], bank, experts[j], rows[k],
                           (unsigned long)bits);
                }
            }
        }
    }
    ifn_inkling_checkpoint_close(checkpoint);
}

int main(int argc, char **argv) {
    if (argc == 2) {
        ifn_test_checkpoint(argv[1]);
        return 0;
    }
    assert(argc == 1);
    ifn_test_bf16();
    ifn_test_expert();
    puts("CPU projections: FP32 dot order, expert row addressing, extents and failure passed");
    return 0;
}
