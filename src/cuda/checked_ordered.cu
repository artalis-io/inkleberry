/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original launch adapters. Retained ABI and device code unchanged. */
#include "../engine/ordered/checked.h"
#include "ordered_bf16.hpp"
#include "ordered_gdp.hpp"

extern "C" int ifn_checked_bf16_project(const void *weights, size_t bytes, const float *input,
                                        size_t cols, float *out, size_t rows, void *stream) {
    return (int)ifn_cuda::ifn_ordered_linear(weights, bytes, input, cols, out, rows, stream, true);
}

extern "C" int ifn_checked_gdp(const ifn_gdp_coefficients *weights, const ifn_gdp_input *x,
                               const ifn_gdp_state *current, ifn_gdp_state *next,
                               ifn_gdp_result *result, void *stream) {
    return (int)ifn_cuda::ifn_ordered_gdp(weights, x, current, next, result, stream);
}
