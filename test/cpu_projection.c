/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/weights.h"
#include "cpu/decoder.h"
#include "cpu/forward.h"
#include "inkling_geometry.h"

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

static void ifn_test_depth_mix(void) {
    // Unequal scores and cancellation make row order visible. Already
    // normalized rows must reach the weighted sum without another RMS pass.
    const uint8_t query[] = {0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0};
    const float a[] = {1, 0.125f, -0.75f}, b[] = {-1, -2, 1}, c[] = {0, 1, 0.5f};
    const float *rows[] = {a, b, c};
    float scores[3], decoded[3], actual[3];
    assert(ifn_cpu_depth_normalized(query, rows, 3, 3, 1.0f, scores, decoded, actual) == IFN_OK);
    float weights[3], total = 0.0f;
    for (size_t i = 0; i < 3; ++i) {
        weights[i] = expf(rows[i][0] - 1.0f);
        total += weights[i];
    }
    for (size_t d = 0; d < 3; ++d) {
        float expected = 0.0f;
        for (size_t i = 0; i < 3; ++i)
            expected += (weights[i] / total) * rows[i][d];
        assert(actual[d] == expected);
    }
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

static void ifn_test_forward_ops(void) {
    const uint8_t gain[] = {0, 0x40, 0, 0xbf, 0x80, 0x3f};
    float input[] = {-3, 0, 4};
    double scale = 1.0 / sqrt(25.0 / 3.0 + 1e-6);
    assert(ifn_cpu_rmsnorm(input, gain, 3, input) == IFN_OK);
    assert(fabs((double)input[0] + 6 * scale) < 3e-7);
    assert(input[1] == 0.0f);
    assert(fabs((double)input[2] - 4 * scale) < 3e-7);

    /* Each channel has different taps. Check the first steps and several
     * wraparounds against unbounded history instead of another ring. */
    const uint8_t taps[] = {0x80, 0x3f, 0, 0x40, 0x80, 0x40, 0, 0x41,
                            0x80, 0xbf, 0, 0xc0, 0x80, 0xc0, 0, 0xc1};
    const double coefficients[] = {9, 4, 2, 1};
    double sequence[12][2];
    float history[6];
    float out[2];
    for (size_t pos = 0; pos < 12; ++pos) {
        float current[] = {(float)(pos + 1), -0.5f * (float)(pos + 2)};
        for (size_t c = 0; c < 2; ++c)
            sequence[pos][c] = current[c];
        assert(ifn_cpu_static_conv(taps, sizeof taps, history, 6, current, 2, pos, out) == IFN_OK);
        for (size_t c = 0; c < 2; ++c) {
            double expected = 0.0;
            for (size_t lag = 0; lag < 4 && lag <= pos; ++lag) {
                double coefficient =
                    c == 0 ? coefficients[lag] : (lag == 0 ? -7 : -coefficients[lag]);
                expected += coefficient * sequence[pos - lag][c];
            }
            assert(fabs((double)out[c] - expected / sqrt(5.0)) < 8e-6);
        }
    }
    float saved[6];
    memcpy(saved, history, sizeof saved);
    const float malformed[] = {1, NAN};
    assert(ifn_cpu_static_conv(taps, sizeof taps, history, 6, malformed, 2, 12, out) == IFN_FORMAT);
    assert(memcmp(saved, history, sizeof saved) == 0);
}

static void ifn_test_checkpoint_forward(const char *file) {
    ifn_inkling_checkpoint *checkpoint = NULL;
    assert(ifn_inkling_checkpoint_open(file, NULL, NULL, &checkpoint) == IFN_OK);
    ifn_cpu_text_weights weights;
    assert(ifn_cpu_text_bind(checkpoint, &weights) == IFN_OK);
    float hidden[IFN_INKLING_HIDDEN], scratch[IFN_INKLING_HIDDEN];
    static float logits[IFN_INKLING_VOCAB];
    assert(ifn_cpu_text_embed(&weights, IFN_INKLING_VOCAB, hidden) == IFN_INVALID_ARGUMENT);
    assert(ifn_cpu_text_embed(&weights, 42, hidden) == IFN_OK);
    assert(ifn_cpu_text_readout(ifn_cpu_bf16_dot, &weights, hidden, scratch, logits) == IFN_OK);
    const size_t indices[] = {0, 1, 42, 127, 4095, IFN_INKLING_VOCAB - 1};
    for (size_t i = 0; i < sizeof indices / sizeof indices[0]; ++i) {
        uint32_t bits;
        memcpy(&bits, &logits[indices[i]], sizeof bits);
        printf("%zu %08lx\n", indices[i], (unsigned long)bits);
    }
    ifn_inkling_checkpoint_close(checkpoint);
}

static uint32_t ifn_test_greedy(const float *logits) {
    uint32_t best = 0;
    for (uint32_t i = 0; i < IFN_INKLING_VOCAB; ++i) {
        assert(isfinite(logits[i]));
        if (logits[i] > logits[best])
            best = i;
    }
    return best;
}

static bool ifn_test_cancel_visit(void *context) {
    unsigned *checks = context;
    return ++*checks == 4;
}

static void ifn_test_capture_logits(FILE *file, const float *logits) {
    if (file)
        assert(fwrite(logits, sizeof *logits, IFN_INKLING_VOCAB, file) == IFN_INKLING_VOCAB);
}

static void ifn_test_checkpoint_decoder(const char *file, const char *capture,
                                        const ifn_cpu_profile *profile) {
    FILE *logits_file = capture ? fopen(capture, "wb") : NULL;
    assert(!capture || logits_file);
    ifn_inkling_checkpoint *checkpoint = NULL;
    assert(ifn_inkling_checkpoint_open(file, NULL, NULL, &checkpoint) == IFN_OK);
    ifn_cpu_model model;
    assert(ifn_cpu_model_bind(checkpoint, &model) == IFN_OK);
    ifn_cpu_lane *a, *b;
    assert(ifn_cpu_lane_create(&model, 3, NULL, profile, &a) == IFN_OK);
    assert(ifn_cpu_lane_create(&model, 3, NULL, profile, &b) == IFN_OK);
    static float expected_a[IFN_INKLING_VOCAB], expected_b[IFN_INKLING_VOCAB];
    static float actual_a[IFN_INKLING_VOCAB], actual_b[IFN_INKLING_VOCAB];
    const uint32_t prompt[] = {42, 127};
    const uint32_t wrong[] = {42, IFN_INKLING_VOCAB};
    assert(ifn_cpu_lane_prefill(a, wrong, 2, NULL) == IFN_INVALID_ARGUMENT);
    assert(ifn_cpu_lane_prefill(a, prompt, 2, actual_a) == IFN_OK);
    ifn_test_capture_logits(logits_file, actual_a);
    uint32_t next_a = ifn_test_greedy(actual_a);
    printf("prompt A greedy %u\n", next_a);
    fflush(stdout);
    assert(ifn_cpu_lane_advance(a, next_a, expected_a) == IFN_OK);
    ifn_test_capture_logits(logits_file, expected_a);
    assert(ifn_cpu_lane_advance(a, next_a, NULL) == IFN_LIMIT);
    assert(ifn_cpu_lane_advance(b, 61, actual_b) == IFN_OK);
    ifn_test_capture_logits(logits_file, actual_b);
    uint32_t next_b = ifn_test_greedy(actual_b);
    assert(ifn_cpu_lane_advance(b, next_b, expected_b) == IFN_OK);
    ifn_test_capture_logits(logits_file, expected_b);
    if (logits_file)
        assert(fclose(logits_file) == 0);
    printf("singleton decode greedy %u %u\n", ifn_test_greedy(expected_a),
           ifn_test_greedy(expected_b));
    fflush(stdout);

    ifn_cpu_lane_reset(a);
    unsigned checks = 0;
    assert(ifn_cpu_lane_advance_controlled(a, 42, NULL, ifn_test_cancel_visit, &checks) ==
           IFN_CANCELLED);
    assert(checks == 4 && ifn_cpu_lane_advance(a, 42, NULL) == IFN_FORMAT);
    ifn_cpu_lane_reset(a);
    ifn_cpu_lane_reset(b);
    ifn_status results[2];
    ifn_cpu_lane *both[] = {a, b}, *solo[] = {a, NULL};
    float *output[] = {NULL, NULL};
    assert(ifn_cpu_lane_batch_advance(solo, prompt, output, results) == IFN_OK);
    assert(results[0] == IFN_OK);
    const uint32_t prefill[] = {prompt[1], 61};
    assert(ifn_cpu_lane_batch_advance(both, prefill, output, results) == IFN_OK);
    assert(results[0] == IFN_OK && results[1] == IFN_OK);
    const uint32_t decode[] = {next_a, next_b};
    output[0] = actual_a;
    output[1] = actual_b;
    assert(ifn_cpu_lane_batch_advance(both, decode, output, results) == IFN_OK);
    assert(results[0] == IFN_OK && results[1] == IFN_OK);
    assert(memcmp(expected_a, actual_a, sizeof expected_a) == 0);
    assert(memcmp(expected_b, actual_b, sizeof expected_b) == 0);
    assert(ifn_cpu_lane_batch_advance(both, decode, output, results) == IFN_OK);
    assert(results[0] == IFN_LIMIT && results[1] == IFN_OK);
    puts("CPU decoder: prefill-to-decode, unequal lengths, inactive lane, reset and B=2 logits "
         "match");
    ifn_cpu_lane_destroy(b);
    ifn_cpu_lane_destroy(a);
    ifn_inkling_checkpoint_close(checkpoint);
}

int main(int argc, char **argv) {
    if (argc == 2) {
        ifn_test_checkpoint(argv[1]);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--forward") == 0) {
        ifn_test_checkpoint_forward(argv[2]);
        return 0;
    }
    if (argc >= 3 && argc <= 5 && strcmp(argv[1], "--decoder") == 0) {
        const char *name = argc == 5 ? argv[4] : IFN_CPU_SCALAR_PROFILE;
        const ifn_cpu_profile *profile = ifn_cpu_profile_find(name, strlen(name));
        if (!profile)
            return 2;
        ifn_test_checkpoint_decoder(argv[2], argc >= 4 ? argv[3] : NULL, profile);
        return 0;
    }
    assert(argc == 1);
    ifn_test_bf16();
    ifn_test_depth_mix();
    ifn_test_expert();
    ifn_test_forward_ops();
    puts("CPU projections: FP32 dot order, expert row addressing, extents and failure passed");
    return 0;
}
