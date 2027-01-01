/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Compare FP32 sums before reciprocal and BF16 rounding can mask errors. */
#include "engine/device_cuda.h"
#include "ordered_residual.cuh"
#include <cmath>
#include <cstdio>
#include <memory>

namespace ifn_cuda {
constexpr unsigned ifn_count = 37 * 96;
struct ifn_rows {
    float x[ifn_count][3072], sum[ifn_count];
};

static __host__ __device__ unsigned ifn_width(unsigned i) {
    return 768 + 64 * (i % 37);
}

static __global__ void ifn_sums(ifn_rows *data) {
    unsigned i = blockIdx.x;
#ifdef IFN_RMS_VARIANCE_CONTROL
    float sum = ifn_rms_chunks<32, false, true>(data->x[i], ifn_width(i), float(int(i % 17) - 8) / 7);
#else
    float sum = ifn_rms_chunks<ifn_mix_group>(data->x[i], ifn_width(i));
#endif
    if (!threadIdx.x)
        data->sum[i] = sum;
}

static float ifn_value(unsigned trial, unsigned j, unsigned r) {
    // Shift a power-of-two crossing across group and warp boundaries,
    // with half-ULP additions on both sides of the crossing.
    if (trial >= 64) {
        const unsigned edge = (trial < 80 ? 64 : 512) + trial % 16;
        if (!j || j == edge)
            return 1;
        if (j + 1 == edge)
            return 0x1.4p-12f;
        return 0x1p-12f;
    }
    switch (trial) {
    case 0: return 0;
    case 1: return 0x1p-70f;
    case 2: return 0x1p62f;
    case 3: return j == 127 ? NAN : 1;
    case 4: return j == 512 ? INFINITY : 0;
    // At 1, (2^-12)^2 is exactly half an ULP. Construct both incoming
    // parities at the first group boundary by varying the second addend.
    case 5:
    case 6:
        if (!j)
            return 1;
        if (j < 32)
            return trial == 6 && j == 1 ? 0x1.4p-12f : 0;
        return 0x1p-12f;
    case 7: return (j % 97) ? 0x1p-12f : 1;
    default:
        return std::ldexp(float(int(r >> 8) - 8388608), int(r % trial) - 30);
    }
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto h = std::make_unique<ifn_rows>();
    unsigned r = 17;
    for (unsigned i = 0; i < ifn_count; ++i)
        for (unsigned j = 0; j < ifn_width(i); ++j) {
            r = 1664525u * r + 1013904223u;
            h->x[i][j] = ifn_value(i / 37, j, r);
        }
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof *h) ||
                 b.copy(b.context, storage, h->x, sizeof h->x, IFN_COPY_H2D, s);
    if (!failed) {
        auto *d = static_cast<ifn_rows *>(storage);
        ifn_sums<<<ifn_count, ifn_mix_threads, 0, static_cast<cudaStream_t>(s)>>>(d);
        failed = cudaGetLastError() != cudaSuccess ||
                 b.copy(b.context, h->sum, d->sum, sizeof h->sum, IFN_COPY_D2H, s);
    }
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    if (failed)
        return 1;
    for (unsigned i = 0; i < ifn_count; ++i) {
        float sum = 0;
        for (unsigned j = 0; j < ifn_width(i); ++j) {
            float v = h->x[i][j];
#ifdef IFN_RMS_VARIANCE_CONTROL
            v -= float(int(i % 17) - 8) / 7;
#endif
            volatile float square = v * v;
            sum += square;
        }
        if (sum != h->sum[i] && !(std::isnan(sum) && std::isnan(h->sum[i]))) {
            std::fprintf(stderr, "row %u expected %a got %a\n", i, sum, h->sum[i]);
            return 1;
        }
    }
    std::printf("%u RMS sums matched\n", ifn_count);
}
