/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered expert launch adapters. Retained ABI unchanged. */
#include "../engine/ordered/experts.h"
#include "ordered_route.hpp"
#include "ordered_bf16.hpp"
#include "ordered_mx.hpp"
#include "ordered_expert.hpp"

extern "C" int ifn_checked_bf16_logits(const void *w, size_t bytes, const float *x, size_t cols,
                                       float *y, size_t rows, void *s) {
    return (int)ifn_cuda::ifn_ordered_linear(w, bytes, x, cols, y, rows, s);
}

extern "C" int ifn_checked_sigmoid_route(const float *x, const float *bias, unsigned n, unsigned k,
                                         float gain, ifn_route_work *out, void *s) {
    return (int)ifn_cuda::ifn_ordered_route(x, bias, n, k, gain, out, s);
}

extern "C" int ifn_checked_mxfp4(const uint8_t *w, size_t bytes, const uint8_t *scales,
                                 size_t length, const float *x, size_t cols, float *y, size_t rows,
                                 void *s) {
    return (int)ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e2m1, w, bytes, scales,
                                                length, x, cols, y, rows, s);
}

extern "C" int ifn_checked_capped_square(float *x, unsigned width, float cap, void *s) {
    return (int)ifn_cuda::ifn_ordered_capped_square(x, width, cap, s);
}

extern "C" int ifn_checked_weighted_sum(float *rows, const float *weights, float *sum,
                                        unsigned width, unsigned count, void *s) {
    return (int)ifn_cuda::ifn_ordered_reduce(rows, weights, sum, width, count, s);
}
