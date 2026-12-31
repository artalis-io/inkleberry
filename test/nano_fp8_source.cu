/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Bitwise comparison of disjoint and in-place conversion, including invalid groups. */
#include "engine/device_cuda.h"
#include "cuda/ordered_mx.hpp"
#ifdef IFN_FP8_CURVE_CONTROL
#include "engine/ordered/scaled.h"
#endif
#include <cstdio>
#include <cstring>
#include <memory>
#include <limits>

namespace {
constexpr unsigned ifn_groups = 256 * 4 + 3;
struct ifn_fixture {
    float source[ifn_groups * 128], control[ifn_groups * 128], result[ifn_groups * 128];
#ifdef IFN_FP8_CURVE_CONTROL
    float curve[0x7f80], observer[32768];
#endif
    uint8_t expected[ifn_groups], scales[ifn_groups];
};

#ifdef IFN_FP8_POWER_CONTROL
// Compare all finite exponent fields and both signs, including input
// subnormals, underflow ties, overflow and the fallback shifts.
static __global__ void ifn_check_shifts(unsigned *failed) {
    unsigned lane = threadIdx.x;
    int shift = int(blockIdx.x) - 150;
    if ((lane & 255) == 255)
        return;
    unsigned mantissas[] = {0, 1, 3, 0x3fffff, 0x400000, 0x400001, 0x7fffff};
    for (unsigned m : mantissas) {
        float v = __uint_as_float((lane << 23) | m);
        if (__float_as_uint(ifn_cuda::ifn_scale_fp8<true>(v, shift)) !=
            __float_as_uint(ldexpf(v, shift)))
            atomicOr(failed, 1u);
    }
}
#endif

static int ifn_probe(ifn_device_backend &b, ifn_fixture *d, void *s) {
#ifdef IFN_FP8_POWER_CONTROL
    auto stream = static_cast<cudaStream_t>(s);
    unsigned failed = 0;
    auto flag = reinterpret_cast<unsigned *>(d->result);
    if (b.copy(b.context, flag, &failed, sizeof failed, IFN_COPY_H2D, s))
        return 1;
    ifn_check_shifts<<<301, 512, 0, stream>>>(flag);
    if (cudaGetLastError() != cudaSuccess ||
        b.copy(b.context, &failed, flag, sizeof failed, IFN_COPY_D2H, s) ||
        b.sync(b.context, s) || failed)
        return 1;
    std::puts("scale shifts -150 through 150 matched ldexpf");
#endif
    auto h = std::make_unique<ifn_fixture>();
    auto data = std::make_unique<ifn_fixture>();
    for (unsigned width : {32u, 128u}) {
        unsigned n = width * ifn_groups;
        auto convert = [&](const float *source) {
            return ifn_cuda::ifn_ordered_dynamic_fp8(d->result, n, width, 0, d->scales,
                                                     ifn_groups, s, source);
        };
        if (convert(d->result + 1) != cudaErrorInvalidValue ||
            convert(reinterpret_cast<float *>(d->scales)) != cudaErrorInvalidValue)
            return 1;
        for (unsigned i = 0; i < ifn_groups; ++i) {
            // Adjacent encodings at the 0.875 frexp boundary, and maximal mantissa.
            unsigned bits = (i / 4 % 256) << 23;
            bits |= i % 4 == 3 ? 0x7fffffu : 0x5fffffu + i % 4;
            if (i >= 1024)
                bits = i == 1024 ? 0 : i == 1025 ? 1 : 0x7f800000u;
            for (unsigned j = 0; j < width; ++j) {
                unsigned v = (j ? bits / (1 + j % 9) : bits) | ((j & 1u) << 31);
                std::memcpy(&h->source[i * width + j], &v, sizeof v);
            }
        }
        std::memcpy(h->control, h->source, n * sizeof(float));
        if (b.copy(b.context, d, h.get(), sizeof *d, IFN_COPY_H2D, s))
            return 1;
        // Hold the reference to ldexpf even in the power trial.
        ifn_cuda::ifn_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_clear_minimum, 32, false>
            <<<(ifn_groups + 3) / 4, 128, 0, static_cast<cudaStream_t>(s)>>>(
                d->control, width, 0, d->expected, ifn_groups, d->control);
        if (cudaGetLastError() != cudaSuccess || convert(d->source) || b.copy(b.context, data.get(), d, sizeof *d, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || std::memcmp(data->source, h->source, n * sizeof(float)) ||
            std::memcmp(data->control, data->result, n * sizeof(float)) ||
            std::memcmp(data->expected, data->scales, ifn_groups))
            return 1;
        std::printf("width %u: %u exact groups, source intact\n", width, ifn_groups);
    }
#ifdef IFN_FP8_CURVE_CONTROL
    constexpr unsigned count = 32768;
    for (unsigned i = 0; i < 0x7f80; ++i)
        h->curve[i] = float(i % 4093) / 257;
    for (unsigned sign = 0; sign < 2; ++sign) {
        for (unsigned i = 0; i < count; ++i) {
            unsigned bits = (sign << 31) | (i << 16);
            std::memcpy(&h->source[i], &bits, sizeof bits);
        }
        std::memcpy(h->observer, h->source, sizeof h->observer);
        if (b.copy(b.context, d, h.get(), sizeof *d, IFN_COPY_H2D, s) ||
            !ifn_checked_observed_groups(d->source, count, d->curve, 0x7f80,
                                         d->source + 1, d->scales, s) ||
            !ifn_checked_observed_groups(d->source, count, d->curve, 0x7f7f,
                                         d->result, d->scales, s) ||
            ifn_checked_curve_square(d->observer, count, d->curve, 0x7f80, s) ||
            ifn_cuda::ifn_ordered_dynamic_fp8(d->control, count, 32, 0, d->expected,
                                              count / 32, s, d->observer) ||
            ifn_checked_observed_groups(d->source, count, d->curve, 0x7f80,
                                         d->result, d->scales, s) ||
            b.copy(b.context, data.get(), d, sizeof *d, IFN_COPY_D2H, s) || b.sync(b.context, s) ||
            std::memcmp(data->source, data->observer, sizeof h->observer) ||
            std::memcmp(data->control, data->result, sizeof h->observer) ||
            std::memcmp(data->expected, data->scales, count / 32))
            return 1;
    }
    std::puts("65536 curve inputs matched observer, projection and scale bytes");
#ifdef IFN_FP8_ROUND_CONTROL
    for (unsigned tail : {0x7fffu, 0x8000u, 0x8001u}) {
        for (unsigned sign = 0; sign < 2; ++sign) {
            for (unsigned i = 0; i < count; ++i) {
                unsigned bits = (sign << 31) | (i << 16) | tail;
                std::memcpy(&h->source[i], &bits, sizeof bits);
            }
            std::memcpy(h->observer, h->source, sizeof h->observer);
            if (b.copy(b.context, d, h.get(), sizeof *d, IFN_COPY_H2D, s) ||
                ifn_checked_round_row(d->observer, count, s) ||
                ifn_cuda::ifn_ordered_dynamic_fp8(d->control, count, 32, 0, d->expected,
                                                  count / 32, s, d->observer) ||
                ifn_checked_observed_groups(d->source, count, nullptr, 0,
                                             d->result, d->scales, s) ||
                b.copy(b.context, data.get(), d, sizeof *d, IFN_COPY_D2H, s) || b.sync(b.context, s) ||
                std::memcmp(data->source, data->observer, sizeof h->observer) ||
                std::memcmp(data->control, data->result, sizeof h->observer) ||
                std::memcmp(data->expected, data->scales, count / 32))
                return 1;
        }
    }
    std::puts("196608 rounding inputs matched observer, projection and scale bytes");
#endif
#endif
#ifdef IFN_FP8_STAGE_CONTROL
    for (unsigned fault = 0; fault <= 9; ++fault) {
        for (unsigned j = 0; j < 1152; ++j) {
            h->source[j] = j < 640 ? float(int(j % 71) - 30) * 1e-14f : float(j - 640) / 123;
            h->result[j] = -789;
        }
        if (fault < 9)
            h->source[128 * fault + 127] = std::numeric_limits<float>::infinity();
        std::memcpy(h->control, h->source, 1152 * sizeof(float));
        auto stage = [&](float *slot) {
            return ifn_checked_sparse_groups(d->source, d->source + 512, d->source + 640,
                                              d->source + 896, d->scales, slot,
                                              d->result + 257, d->result + 515, s);
        };
        if (b.copy(b.context, d, h.get(), sizeof *d, IFN_COPY_H2D, s) ||
            stage(d->source + 511) != cudaErrorInvalidValue ||
            stage(d->result + 130) != cudaErrorInvalidValue ||
            ifn_checked_fp8_groups(d->control, 512, 128, 1e-10f, d->expected, 4, s) ||
            ifn_checked_fp8_groups(d->control + 512, 128, 128, 1e-10f, d->expected + 4, 1, s) ||
            ifn_checked_fp8_groups(d->control + 640, 256, 128, 0, d->expected + 5, 2, s) ||
            ifn_checked_fp8_groups(d->control + 896, 256, 128, 0, d->expected + 7, 2, s) ||
            stage(d->result + 1) ||
            b.copy(b.context, data.get(), d, sizeof *d, IFN_COPY_D2H, s) || b.sync(b.context, s) ||
            std::memcmp(data->source, data->control, 1152 * sizeof(float)) ||
            std::memcmp(data->scales, data->expected, 9) ||
            (fault < 9 && data->scales[fault] != 255))
            return 1;
        std::memcpy(h->result + 1, data->control + 512, 128 * sizeof(float));
        std::memcpy(h->result + 257, data->control + 640, 256 * sizeof(float));
        std::memcpy(h->result + 515, data->control + 896, 256 * sizeof(float));
        if (std::memcmp(data->result, h->result, 1152 * sizeof(float)))
            return 1;
    }
    std::puts("sparse slots, canaries, observer and scales matched all nine fault locations");
#endif
    return 0;
}
}

int main() {
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *d = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &d, sizeof(ifn_fixture)) ||
                 ifn_probe(b, static_cast<ifn_fixture *>(d), s);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (d && b.release(b.context, d))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
