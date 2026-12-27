/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Single-device qualification consumer only. Run under run_cuda_smoke.py. */
#include "cuda/ordered_bf16.hpp"
#include "engine/device_cuda.h"
extern "C" {
#include "cpu/weights.h"
#include "model/nemochonk/text.h"
}
#include <cstdio>
#include <cstring>
#include <cmath>

static int ifn_compare(const unsigned char *matrix, size_t rows, size_t cols) {
    float x[3072], actual[257], expected[257];
    if (!matrix || !rows || rows > 257 || !cols || cols > 3072)
        return 1;
    for (size_t j = 0; j < cols; j++)
        x[j] = (float)((int)(j % 97) - 48) / 97;
    for (size_t i = 0; i < rows; i++)
        if (ifn_cpu_bf16_dot(matrix + i * cols * 2, cols * 2, x, cols, expected + i))
            return 1;
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *weights = nullptr, *input = nullptr, *output = nullptr;
    size_t bytes = rows * cols * 2;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
                 b.allocate(b.context, &weights, bytes) ||
                 b.allocate(b.context, &input, cols * sizeof(float)) ||
                 b.allocate(b.context, &output, rows * sizeof(float)) ||
                 b.copy(b.context, weights, matrix, bytes, IFN_COPY_H2D, stream) ||
                 b.copy(b.context, input, x, cols * sizeof(float), IFN_COPY_H2D, stream);
    if (!failed) {
        auto launch = [&](size_t n) {
            return ifn_cuda::ifn_ordered_linear(weights, n, static_cast<float *>(input), cols,
                                                static_cast<float *>(output), rows, stream);
        };
        failed = launch(bytes - 1) != cudaErrorInvalidValue || launch(bytes) != cudaSuccess ||
                 b.copy(b.context, actual, output, rows * sizeof(float), IFN_COPY_D2H, stream);
    }
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (output && b.release(b.context, output))
        failed = 1;
    if (input && b.release(b.context, input))
        failed = 1;
    if (weights && b.release(b.context, weights))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    if (failed)
        return 1;
    for (size_t i = 0; i < rows; i++)
        if (!std::isfinite(actual[i]) || std::memcmp(actual + i, expected + i, sizeof(float))) {
            std::fprintf(stderr, "row %zu expected %.9g got %.9g\n", i, (double)expected[i],
                         (double)actual[i]);
            return 1;
        }
    std::printf("ordered BF16 %zu x %zu bitwise pass\n", rows, cols);
    return 0;
}

int main(int argc, char **argv) {
    unsigned char matrix[257 * 33 * 2];
    for (size_t i = 0; i < sizeof matrix / 2; i++) {
        matrix[2 * i] = (unsigned char)(i * 13);
        matrix[2 * i + 1] = (unsigned char)(60 + i % 5 + (i % 7 ? 0 : 128));
    }
    if (ifn_compare(matrix, 257, 33))
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {};
    ifn_nano_text text = {};
    int failed = ifn_nano_open(argv[1], 1, nullptr, &owner) || ifn_nano_bind_text(&owner, &text) ||
                 ifn_compare(text.output, 257, 3072) ||
                 ifn_compare(text.blocks[0].gdp.q, 257, 3072) ||
                 ifn_compare(text.blocks[3].router.gate, 257, 3072);
    ifn_nano_close(&owner);
    return failed;
}
