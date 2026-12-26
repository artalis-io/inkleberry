/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/decoder.h"
#include "cpu/small_attention.h"
#include <assert.h>
#include <math.h>
#if defined(__linux__)
#include <pthread.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <string.h>

#define IFN_CONTEXT_TOKENS (IFN_CPU_WINDOW + 5)
#define IFN_CONTEXT_PEER 17

static bool ifn_test_capture(size_t lane, size_t position) {
    return lane == 0 ? position >= IFN_CPU_WINDOW - 2 : position >= IFN_CONTEXT_PEER - 1;
}

static int ifn_test_window_sign(size_t position) {
    const int signs[] = {1, 1, -1, 1, -1, -1, 1};
    return signs[position % (sizeof signs / sizeof *signs)];
}

/* Each fixture matrix row has at most one nonzero entry. This makes the
 * rollover test inexpensive at full Small projection dimensions. */
static ifn_status ifn_test_sparse_projection(const uint8_t *weights, size_t bytes,
                                             const float *input, size_t count, float *out) {
    if (bytes != 2 * count)
        return IFN_INVALID_ARGUMENT;
    if (weights[1] == 0x3f) {
        *out = input[0];
    } else if (count == IFN_SMALL_MODEL_HEADS * IFN_CPU_HEAD &&
               weights[2 * 5 * IFN_CPU_HEAD + 1] == 0x3f) {
        *out = input[5 * IFN_CPU_HEAD];
    } else {
        *out = 0.0f;
    }
    return IFN_OK;
}

/* Select the adapter outside the fixture. Inlining the Small adapter here
 * would reserve its scratch even on the constrained Mini thread. */
typedef ifn_status (*ifn_test_attention_fn)(ifn_cpu_bf16_dot_fn, const ifn_cpu_attention_weights *,
                                            ifn_cpu_attention_state *, size_t,
                                            const float *const[3], float *, size_t, float *);

static void ifn_test_window_fixture(size_t capacity, size_t start, ifn_test_attention_fn attention,
                                    ifn_cpu_bf16_dot_fn dot) {
    const bool small = attention == ifn_cpu_small_attention;

    enum {
        IFN_TEST_SMALL_WIDTH = IFN_SMALL_MODEL_HIDDEN,
        IFN_TEST_SMALL_QUERY = IFN_SMALL_MODEL_HEADS * IFN_CPU_HEAD
    };

    static uint8_t zero[2 * IFN_TEST_SMALL_QUERY * IFN_TEST_SMALL_WIDTH];
    static uint8_t value_weights[2 * IFN_INKLING_KV * IFN_TEST_SMALL_WIDTH];
    static uint8_t output_weights[2 * IFN_TEST_SMALL_WIDTH * IFN_TEST_SMALL_QUERY];
    value_weights[0] = 0x80;
    value_weights[1] = 0x3f;
    /* Small head 5 belongs to KV head 0. A divisor of three would map
     * it to an empty KV head and fail the rolling oracle. */
    output_weights[0] = small ? 0 : 0x80;
    output_weights[1] = small ? 0 : 0x3f;
    output_weights[2 * 5 * IFN_CPU_HEAD] = small ? 0x80 : 0;
    output_weights[2 * 5 * IFN_CPU_HEAD + 1] = small ? 0x3f : 0;
    ifn_cpu_attention_weights layer = {.q = zero,
                                       .k = zero,
                                       .v = value_weights,
                                       .relative = zero,
                                       .gate = zero,
                                       .sink = zero,
                                       .o = output_weights,
                                       .q_scale = zero,
                                       .rel_scale = zero,
                                       .bias_table = zero,
                                       .key_taps = zero,
                                       .value_taps = zero};
    static float keys[IFN_CPU_WINDOW * IFN_INKLING_KV], values[IFN_CPU_WINDOW * IFN_INKLING_KV];
    /* Fixture storage is independent of the stack under test. Run serially. */
    static ifn_cpu_attention_state history;
    memset(&history, 0, sizeof history);
    history.keys = keys;
    history.values = values;
    history.capacity = capacity;
    static float input[IFN_TEST_SMALL_WIDTH] = {0}, scores[IFN_CPU_WINDOW],
                 output[IFN_TEST_SMALL_WIDTH];
    const float *inputs[] = {input, input, input};
    const double amplitude = 1.0 / sqrt(5.0) / sqrt(1.0 / (5.0 * IFN_CPU_HEAD) + 1e-6);
    /* Prime the known cache directly so the production window boundary
     * is exercised in the fast host suite as well as by full-model prefill. */
    for (size_t pos = 0; pos < start; ++pos) {
        values[(pos % capacity) * IFN_INKLING_KV] = (float)(amplitude * ifn_test_window_sign(pos));
        history.value_conv[(pos % 3) * IFN_INKLING_KV] = (float)ifn_test_window_sign(pos);
    }
    for (size_t position = start; position < start + 7; ++position) {
        input[0] = (float)ifn_test_window_sign(position);
        ifn_status status =
            attention(dot, &layer, &history, position, inputs, scores, IFN_CPU_WINDOW, output);
        assert(status == IFN_OK);
        size_t first = position < capacity ? 0 : position + 1 - capacity;
        int sum = 0;
        for (size_t i = first; i <= position; ++i)
            sum += ifn_test_window_sign(i);
        /* Uniform attention includes a zero-valued sink. With zero gate
         * logits, the output projection sees one half of the weighted sum. */
        const double expected = 0.5 * amplitude * sum / (double)(position + 2 - first);
        assert(fabs((double)output[0] - expected) < 2e-4);
        for (size_t i = 1; i < (small ? IFN_TEST_SMALL_WIDTH : IFN_CPU_H); ++i)
            assert(output[i] == 0.0f);
    }
}

static void *ifn_test_mini_stack(void *unused) {
    (void)unused;
    ifn_test_window_fixture(3, 0, ifn_cpu_mini_attention, ifn_cpu_bf16_dot);
    ifn_test_window_fixture(IFN_CPU_WINDOW, IFN_CPU_WINDOW - 2, ifn_cpu_mini_attention,
                            ifn_cpu_bf16_dot);
    if (ifn_cpu_avx2_available()) {
        const ifn_cpu_profile *profile =
            ifn_cpu_profile_find(IFN_CPU_AVX2_PROFILE, sizeof IFN_CPU_AVX2_PROFILE - 1);
        assert(profile);
        ifn_test_window_fixture(IFN_CPU_WINDOW, IFN_CPU_WINDOW - 2, ifn_cpu_mini_attention,
                                profile->bf16);
        puts("Mini AVX2 attention passed");
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--window-fixture")) {
#if defined(__linux__)
        pthread_attr_t attr;
        pthread_t thread;
        assert(!pthread_attr_init(&attr));
        long minimum = sysconf(_SC_THREAD_STACK_MIN);
        assert(minimum > 0);
        size_t stack_bytes = minimum > 64 * 1024 ? (size_t)minimum : 64 * 1024;
        assert(!pthread_attr_setstacksize(&attr, stack_bytes));
        assert(!pthread_create(&thread, &attr, ifn_test_mini_stack, NULL));
        assert(!pthread_attr_destroy(&attr));
        assert(!pthread_join(thread, NULL));
        printf("Mini attention passed on a %zu-byte thread stack\n", stack_bytes);
#else
        ifn_test_mini_stack(NULL);
#endif
        ifn_test_window_fixture(IFN_CPU_WINDOW, IFN_CPU_WINDOW - 2, ifn_cpu_small_attention,
                                ifn_test_sparse_projection);
        puts("CPU attention: partial, full and wrapped local windows match the rolling reference");
        return 0;
    }
    if ((argc != 5 && argc != 6) || (strcmp(argv[1], "singleton") && strcmp(argv[1], "cohort"))) {
        fputs("usage: cpu-context singleton|cohort CHECKPOINT TOKEN_IDS LOGITS [PROFILE]\n",
              stderr);
        return 2;
    }
    const bool cohort = !strcmp(argv[1], "cohort");
    const char *name = argc == 6 ? argv[5] : IFN_CPU_SCALAR_PROFILE;
    const ifn_cpu_profile *profile = ifn_cpu_profile_find(name, strlen(name));
    if (!profile) {
        fputs("CPU profile is unavailable on this build or host\n", stderr);
        return 2;
    }
    static uint32_t first[IFN_CONTEXT_TOKENS], second[IFN_CONTEXT_PEER + 2];
    const size_t lengths[] = {sizeof first / sizeof *first, sizeof second / sizeof *second};
    uint32_t *tokens[] = {first, second};
    FILE *fixture = fopen(argv[3], "r");
    assert(fixture);
    for (size_t lane = 0; lane < 2; ++lane) {
        for (size_t i = 0; i < lengths[lane]; ++i) {
            unsigned token;
            assert(fscanf(fixture, "%u", &token) == 1 && token < IFN_INKLING_VOCAB);
            tokens[lane][i] = token;
        }
    }
    char extra;
    assert(fscanf(fixture, " %c", &extra) == EOF && !ferror(fixture));
    assert(!fclose(fixture));
    FILE *capture = fopen(argv[4], "wbx");
    assert(capture);
    ifn_inkling_checkpoint *checkpoint = NULL;
    assert(ifn_inkling_checkpoint_open(argv[2], NULL, NULL, &checkpoint) == IFN_OK);
    ifn_cpu_model model;
    assert(ifn_cpu_model_bind(checkpoint, &model) == IFN_OK);
    /* Rows are emitted in stable lane-major order in both modes. */
    static float long_rows[7][IFN_INKLING_VOCAB], short_rows[3][IFN_INKLING_VOCAB];
    float(*rows[])[IFN_INKLING_VOCAB] = {long_rows, short_rows};
    size_t written[2] = {0, 0};
    ifn_cpu_lane *lanes[2] = {NULL, NULL};
    for (size_t i = 0; i < 2; ++i)
        assert(ifn_cpu_lane_create(&model, lengths[i], NULL, profile, &lanes[i]) == IFN_OK);
    if (!cohort) {
        for (size_t i = 0; i < 2; ++i) {
            for (size_t pos = 0; pos < lengths[i]; ++pos) {
                float *logits = ifn_test_capture(i, pos) ? rows[i][written[i]++] : NULL;
                assert(ifn_cpu_lane_advance(lanes[i], tokens[i][pos], logits) == IFN_OK);
                if ((pos + 1) % 64 == 0)
                    fprintf(stderr, "singleton lane %zu completed %zu/%zu positions\n", i, pos + 1,
                            lengths[i]);
            }
        }
    } else {
        for (size_t pos = 0; pos < lengths[0]; ++pos) {
            ifn_cpu_lane *active[2] = {lanes[0], pos < lengths[1] ? lanes[1] : NULL};
            uint32_t input[2] = {first[pos], active[1] ? second[pos] : 0};
            float *logits[2] = {NULL, NULL};
            for (size_t i = 0; i < 2; ++i)
                if (active[i] && ifn_test_capture(i, pos))
                    logits[i] = rows[i][written[i]++];
            ifn_status status[2];
            assert(ifn_cpu_lane_batch_advance(active, input, logits, status) == IFN_OK);
            assert(status[0] == IFN_OK && status[1] == IFN_OK);
            if ((pos + 1) % 64 == 0)
                fprintf(stderr, "cohort completed %zu/%zu positions\n", pos + 1, lengths[0]);
        }
    }
    assert(written[0] == 7 && written[1] == 3);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t row = 0; row < written[i]; ++row) {
            for (size_t j = 0; j < IFN_INKLING_VOCAB; ++j)
                assert(isfinite(rows[i][row][j]));
            assert(fwrite(rows[i][row], sizeof(float), IFN_INKLING_VOCAB, capture) ==
                   IFN_INKLING_VOCAB);
        }
        ifn_cpu_lane_destroy(lanes[i]);
    }
    assert(!fclose(capture));
    ifn_inkling_checkpoint_close(checkpoint);
    return 0;
}
