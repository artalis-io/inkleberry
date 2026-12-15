/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Exhaustive finite E4M3 codes at every admitted exponent, both banks. */
#include "inkling2_small_cuda_projections.cu"

static float ifn_decode_reference(unsigned code, int scale) {
    const int exponent = (code >> 3) & 15;
    const int mantissa = (code & 7) + (exponent ? 8 : 0);
    return std::ldexp(float(mantissa) * (code & 128 ? -1.f : 1.f),
                      (exponent ? exponent : 1) - 10 + scale - 127);
}

int main() {
    constexpr int n = 9 * 2048;
    uint8_t *weights = nullptr, *scales = nullptr;
    __half *values = nullptr;
    ifn_small_resident_weights *table = nullptr;
    if (cudaMallocManaged(&weights, n) || cudaMallocManaged(&scales, n / 32) ||
        cudaMallocManaged(&values, n * sizeof(*values)) || cudaMallocManaged(&table, sizeof(*table)))
        return 1;
    for (int i = 0; i < n; ++i) {
        weights[i] = (i & 127) == 127 ? 0 : i & 255;
        scales[i / 32] = 111 + i / 2048;
    }
    if (ifn_small_cuda_mx_scales(scales, n / 32))
        return 2;
    for (int i = 0; i < 256; ++i) {
        uint8_t x = i;
        if ((ifn_small_cuda_mx_scales(&x, 1) == cudaSuccess) != (111 <= i && i <= 119))
            return 3;
    }
    auto *out = reinterpret_cast<__half2 *>(values);
    for (bool down : {false, true}) {
        *table = {};
        if (down) {
            table->down = weights;
            table->down_scales = scales;
            ifn_mx_expand<true><<<9, 256>>>(table, 0, out);
        } else {
            table->up = weights;
            table->up_scales = scales;
            ifn_mx_expand<false><<<9, 256>>>(table, 0, out);
        }
        if (cudaGetLastError() || cudaDeviceSynchronize())
            return 4;
        for (int i = 0; i < n; ++i) {
            const float ref = ifn_decode_reference(weights[i], scales[i / 32]);
            const float got = __half2float(values[i]) * ifn_mx_inverse;
            if (ref != got || std::signbit(ref) != std::signbit(got))
                return 5;
        }
    }
    if (cudaFree(table) || cudaFree(values) || cudaFree(scales) || cudaFree(weights))
        return 6;
    puts("MXFP8 expansion passed both banks, 254 finite codes and 9 exponents");
    return 0;
}
