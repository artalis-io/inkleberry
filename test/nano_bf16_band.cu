/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private bandwidth trial. Compare to the attributed spark.cu port in
 * spark_bf16.cuh. No checkpoint conversion or runtime dispatch. */
#include "engine/device_cuda.h"
#ifdef IFN_BAND_WRITE_CONTROL
#include "engine/ordered/residual.h"
#endif
#include "spark_bf16.cuh"
#include "bf16_band.cuh"
#include "engine/ordered/bf16_band.h"
extern "C" {
#include "platform/host_clock.h"
}
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
#ifdef IFN_BAND_1536_CONTROL
constexpr unsigned ifn_rows = 3072, ifn_cols = 1536, ifn_matrices = 32;
constexpr unsigned ifn_raw_interval = 30;
#else
constexpr unsigned ifn_rows = 18528, ifn_cols = 3072, ifn_matrices = 4;
constexpr unsigned ifn_raw_interval = 39;
#endif
constexpr unsigned ifn_groups = ifn_rows * ifn_cols / 256;
struct ifn_band {
    unsigned index[ifn_groups];
    alignas(128) unsigned words[ifn_groups * 128];
};
struct ifn_fixture {
    alignas(128) uint16_t raw[ifn_rows * ifn_cols];
    ifn_band packed;
#ifdef IFN_BAND_WRITE_CONTROL
    float rows[9216], expected[9216], actual[9216], factors[6];
#endif
    float control[ifn_rows], trial[ifn_rows];
};

// Keep the sign, mantissa and exponent minus 108. A single exponent
// outside [108,123] selects original bytes for the whole 256-value group.
static unsigned ifn_pack(const uint16_t *src, ifn_band &dst) {
    unsigned cursor = 0;
    for (unsigned g = 0; g < ifn_groups; ++g, src += 256) {
        bool raw = false;
        for (unsigned j = 0; j < 256; ++j)
            raw |= ((src[j] >> 7) & 255u) - 108u >= 16;
        dst.index[g] = cursor | unsigned(raw);
        unsigned *p = dst.words + cursor;
        if (raw) {
            std::memcpy(p, src, 512);
            cursor += 128;
            continue;
        }
        for (unsigned lane = 0; lane < 32; ++lane) {
            unsigned high = 0;
            for (unsigned k = 0; k < 2; ++k) {
                unsigned low = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned v = src[lane * 8 + k * 4 + j];
                    low |= (v & 255u) << (j * 8);
                    unsigned nibble = ((v & 0x7fffu) >> 8) - 54u + ((v >> 15) << 3);
                    high |= nibble << (j * 8 + k * 4);
                }
                p[lane + k * 32] = low;
            }
            p[lane + 64] = high;
        }
        cursor += 96;
    }
    return cursor;
}

static __global__ void ifn_compare_band(const ifn_fixture *f, unsigned *bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ifn_groups * 32)
        return;
    uint4 v = ifn_read_band(f->packed.index, f->packed.words, i / 32, i % 32);
    const uint16_t *src = f->raw + i * 8;
    unsigned words[] = {v.x, v.y, v.z, v.w};
    for (unsigned j = 0; j < 8; ++j)
        if ((uint16_t)(words[j / 2] >> (16 * (j % 2))) != src[j])
            atomicOr(bad, 1u);
}

struct ifn_device_rows {
    ifn_fixture f[ifn_matrices];
    float4 x[ifn_cols / 4];
    unsigned bad;
};

static int ifn_launch_band(ifn_device_rows *d, unsigned i, bool packed, cudaStream_t s) {
    auto &f = d->f[i];
#ifdef IFN_BAND_1536_CONTROL
    if (packed)
        return ifn_checked_band_project_1536(f.packed.index, ifn_groups, f.packed.words,
                                             reinterpret_cast<const float *>(d->x), f.trial, ifn_rows, s);
    constexpr bool round = true;
#else
    if (packed)
        return ifn_checked_band_logits(f.packed.index, ifn_groups, f.packed.words,
                                       reinterpret_cast<const float *>(d->x), f.trial, ifn_rows, s);
    constexpr bool round = false;
#endif
    ifn_spark_bf16_gemv<<<ifn_rows / 4, 128, 0, s>>>(
        reinterpret_cast<const uint4 *>(f.raw), d->x, f.control, ifn_rows, ifn_cols, round);
    return cudaGetLastError() != cudaSuccess;
}

#ifdef IFN_BAND_WRITE_CONTROL
static int ifn_write_trial(ifn_device_rows *d, unsigned i, bool fused, cudaStream_t s,
                           bool inplace = false) {
    auto &f = d->f[i];
    if (fused)
        return ifn_checked_band_write(f.packed.index, ifn_groups, f.packed.words,
                                      reinterpret_cast<const float *>(d->x), f.trial, f.rows,
                                      f.factors, inplace ? f.rows : f.actual, s);
    return ifn_checked_band_project_1536(f.packed.index, ifn_groups, f.packed.words,
                                          reinterpret_cast<const float *>(d->x), f.control, ifn_rows, s) ||
           ifn_checked_prepared_write(f.rows, f.control, f.factors, f.expected, s);
}
#endif

static int ifn_trial(ifn_device_backend &b, ifn_device_rows *d, cudaStream_t s,
                     ifn_fixture &h, ifn_band &copy, float4 *input, unsigned &bad) {
    if (b.copy(b.context, d->x, input, sizeof d->x, IFN_COPY_H2D, s) ||
        b.copy(b.context, &d->bad, &bad, sizeof bad, IFN_COPY_H2D, s))
        return 1;
#ifdef IFN_BAND_1536_CONTROL
    auto reject = [&](unsigned entries, unsigned rows, unsigned shift) {
        auto &f = d->f[0];
        return ifn_checked_band_project_1536(f.packed.index, entries, f.packed.words,
                                             reinterpret_cast<const float *>(d->x) + shift,
                                             f.trial, rows, s) == cudaErrorInvalidValue;
    };
    if (!reject(ifn_groups * 2, ifn_rows, 0) || !reject(ifn_groups - 1, ifn_rows, 0) ||
        !reject(ifn_groups, ifn_rows, 1) || !reject(ifn_groups - 6, ifn_rows - 1, 0) ||
        !reject(0, 0, 0) || !reject(0, 1u << 31, 0))
        return 1;
#endif
    unsigned seed = 49;
    for (unsigned i = 0; i < ifn_matrices; ++i) {
        for (unsigned j = 0; j < ifn_rows * ifn_cols; ++j) {
            seed = 1664525u * seed + 1013904223u;
            h.raw[j] = (uint16_t)((seed & 0x80000000u) >> 16 | (108u << 7) + ((seed >> 8) & 2047u));
            if (j % (ifn_raw_interval * 256) == 0)
                h.raw[j] = ((j / (ifn_raw_interval * 256)) & 1) ? 0x8000 : 0x3f80;
        }
#ifdef IFN_BAND_1536_CONTROL
        // Model the outlier layer. Keep the 615 regularly spaced exceptions
        // and force exactly 3629 additional groups outside the exponent band.
        if (i == ifn_matrices - 1) {
            unsigned extra = 3629;
            for (unsigned g = 0; g < ifn_groups && extra; ++g)
                if (g % ifn_raw_interval) {
                    h.raw[g * 256] = 0x3f80;
                    --extra;
                }
        }
#endif
        unsigned words = ifn_pack(h.raw, h.packed);
#ifdef IFN_BAND_1536_CONTROL
        if (words != 96 * ifn_groups + 32 * (i == ifn_matrices - 1 ? 4244 : 615))
            return 1;
#endif
        auto &f = d->f[i];
        auto append = [&](unsigned first, unsigned groups, unsigned capacity) {
            return ifn_checked_band_append(f.raw + first * 256, groups, first, f.packed.index,
                                           ifn_groups, f.packed.words, capacity, &d->bad, s);
        };
        auto invalid = [&]() {
            return b.copy(b.context, &bad, &d->bad, sizeof bad, IFN_COPY_D2H, s) ||
                   b.sync(b.context, s);
        };
        if (b.copy(b.context, f.raw, h.raw, sizeof h.raw, IFN_COPY_H2D, s) ||
            !append(0, 0, words) || !append(1, ifn_groups, words) ||
            append(0, ifn_groups, words - 1) || invalid() || !bad)
            return 1;
        // Split after an odd number of groups, including a raw last group.
        constexpr unsigned split = 2 * ifn_raw_interval + 1;
        if (append(0, split, words) || invalid() || bad ||
            append(split, ifn_groups - split, words) || invalid() || bad ||
            b.copy(b.context, &copy, &f.packed, sizeof h.packed.index + words * 4,
                   IFN_COPY_D2H, s) || b.sync(b.context, s) ||
            std::memcmp(&copy, &h.packed, sizeof h.packed.index + words * 4))
            return 1;
        ifn_compare_band<<<ifn_groups / 4, 128, 0, s>>>(&f, &d->bad);
        if (cudaGetLastError() != cudaSuccess || ifn_launch_band(d, i, false, s) ||
            ifn_launch_band(d, i, true, s) ||
            b.copy(b.context, h.control, f.control, sizeof h.control, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.trial, f.trial, sizeof h.trial, IFN_COPY_D2H, s) ||
            b.copy(b.context, &bad, &d->bad, sizeof bad, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || bad || std::memcmp(h.control, h.trial, sizeof h.trial))
            return 1;
#ifdef IFN_BAND_1536_CONTROL
        // Compare the unrounded sums too. A BF16 match can hide errors.
        ifn_spark_bf16_gemv<<<ifn_rows / 4, 128, 0, s>>>(
            reinterpret_cast<const uint4 *>(f.raw), d->x, f.control, ifn_rows, ifn_cols, false);
        if (cudaGetLastError() != cudaSuccess)
            return 1;
        ifn_band_gemv<6, 6><<<ifn_rows / 4, 128, 0, s>>>(f.packed.index, f.packed.words,
                                                        d->x, f.trial, false);
        if (cudaGetLastError() != cudaSuccess ||
            b.copy(b.context, h.control, f.control, sizeof h.control, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.trial, f.trial, sizeof h.trial, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || std::memcmp(h.control, h.trial, sizeof h.trial))
            return 1;
#endif
#ifdef IFN_BAND_WRITE_CONTROL
        const float factors[] = {0.0f, 0.94f, 1.77f, 0.97f, 0.76f, 1.0f};
        for (unsigned j = 0; j < 9216; ++j)
            h.rows[j] = (int(j % 331) - 154) / 37.0f;
        if (!ifn_checked_band_write(f.packed.index, ifn_groups, f.packed.words,
                                    reinterpret_cast<const float *>(d->x), f.trial, f.rows,
                                    f.factors, f.rows + 1, s) ||
            b.copy(b.context, f.factors, factors, sizeof factors, IFN_COPY_H2D, s) ||
            b.copy(b.context, f.rows, h.rows, sizeof h.rows, IFN_COPY_H2D, s) ||
            ifn_write_trial(d, i, false, s) || ifn_write_trial(d, i, true, s) ||
            ifn_write_trial(d, i, true, s, true) ||
            b.copy(b.context, h.control, f.control, sizeof h.control, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.trial, f.trial, sizeof h.trial, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.rows, f.rows, sizeof h.rows, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.expected, f.expected, sizeof h.expected, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.actual, f.actual, sizeof h.actual, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || std::memcmp(h.control, h.trial, sizeof h.trial) ||
            std::memcmp(h.expected, h.actual, sizeof h.expected) ||
            std::memcmp(h.expected, h.rows, sizeof h.expected))
            return 1;
#endif
        std::printf("matched %u raw %zu packed %zu\n", i, sizeof h.raw,
                    sizeof h.packed.index + words * 4);
    }
    for (unsigned arm = 0; arm < 3; ++arm) {
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < 128; ++i)
#ifdef IFN_BAND_WRITE_CONTROL
                if (ifn_write_trial(d, i % ifn_matrices, arm == 1, s))
#else
                if (ifn_launch_band(d, i % ifn_matrices, arm == 1, s))
#endif
                    return 1;
            if (b.sync(b.context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                std::printf("arm %u us %.4f\n", arm, double(end - start) / 128000.0);
        }
    }
    return 0;
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto h = std::make_unique<ifn_fixture>();
    auto copy = std::make_unique<ifn_band>();
    float4 input[ifn_cols / 4];
    for (unsigned i = 0; i < ifn_cols / 4; ++i)
        input[i] = make_float4(0.75f, float(int(i % 11) - 5), -0.625f, float(i) / 1024);
    unsigned bad = 0;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof(ifn_device_rows)) ||
                 ifn_trial(b, static_cast<ifn_device_rows *>(storage), static_cast<cudaStream_t>(s),
                           *h, *copy, input, bad);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
