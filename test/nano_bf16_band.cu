/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private bandwidth trial. Compare to the attributed spark.cu port in
 * spark_bf16.cuh. No checkpoint conversion or runtime dispatch. */
#include "engine/device_cuda.h"
#include "spark_bf16.cuh"
extern "C" {
#include "platform/host_clock.h"
}
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
constexpr unsigned ifn_rows = 18528, ifn_cols = 3072, ifn_matrices = 4;
constexpr unsigned ifn_groups = ifn_rows * ifn_cols / 256;
struct ifn_band {
    unsigned index[ifn_groups];
    alignas(128) unsigned words[ifn_groups * 128];
};
struct ifn_fixture {
    alignas(128) uint16_t raw[ifn_rows * ifn_cols];
    ifn_band packed;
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

static __device__ unsigned ifn_expand(unsigned n) {
    return ((n & 0x07070707u) + 0x36363636u) | ((n & 0x08080808u) << 4);
}

static __device__ uint4 ifn_read_band(const ifn_band *b, unsigned g, unsigned lane) {
    unsigned entry = b->index[g];
    const unsigned *p = b->words + (entry & ~1u);
    if (entry & 1)
        return make_uint4(p[4 * lane], p[4 * lane + 1], p[4 * lane + 2], p[4 * lane + 3]);
    unsigned a = p[lane], c = p[lane + 32], h = p[lane + 64];
    unsigned l = ifn_expand(h), r = ifn_expand(h >> 4);
    return make_uint4(__byte_perm(a, l, 0x5140), __byte_perm(a, l, 0x7362),
                      __byte_perm(c, r, 0x5140), __byte_perm(c, r, 0x7362));
}

static __global__ void ifn_compare_band(const ifn_fixture *f, unsigned *bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ifn_groups * 32)
        return;
    uint4 v = ifn_read_band(&f->packed, i / 32, i % 32);
    const uint16_t *src = f->raw + i * 8;
    unsigned words[] = {v.x, v.y, v.z, v.w};
    for (unsigned j = 0; j < 8; ++j)
        if ((uint16_t)(words[j / 2] >> (16 * (j % 2))) != src[j])
            atomicOr(bad, 1u);
}

static __global__ void ifn_band_gemv(const ifn_band *b, const float4 *input, float *out) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc = 0;
#pragma unroll 4
    for (unsigned j = 0; j < ifn_cols / 256; ++j) {
        uint4 v = ifn_read_band(b, row * (ifn_cols / 256) + j, lane);
        unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            float4 a = input[64 * j + lane * 2 + k];
            unsigned lo = words[2 * k], hi = words[2 * k + 1];
            acc = __fmaf_rn(__uint_as_float(lo << 16), a.x, acc);
            acc = __fmaf_rn(__uint_as_float(lo & 0xffff0000u), a.y, acc);
            acc = __fmaf_rn(__uint_as_float(hi << 16), a.z, acc);
            acc = __fmaf_rn(__uint_as_float(hi & 0xffff0000u), a.w, acc);
        }
    }
    for (unsigned d = 16; d; d >>= 1)
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, d));
    if (!lane)
        out[row] = acc;
}

struct ifn_device_rows {
    ifn_fixture f[ifn_matrices];
    float4 x[ifn_cols / 4];
    unsigned bad;
};

static int ifn_launch_band(ifn_device_rows *d, unsigned i, bool packed, cudaStream_t s) {
    auto &f = d->f[i];
    if (packed)
        ifn_band_gemv<<<ifn_rows / 4, 128, 0, s>>>(&f.packed, d->x, f.trial);
    else
        ifn_spark_bf16_gemv<<<ifn_rows / 4, 128, 0, s>>>(
            reinterpret_cast<const uint4 *>(f.raw), d->x, f.control, ifn_rows, ifn_cols, false);
    return cudaGetLastError() != cudaSuccess;
}

static int ifn_trial(ifn_device_backend &b, ifn_device_rows *d, cudaStream_t s,
                     ifn_fixture &h, float4 *input, unsigned &bad) {
    if (b.copy(b.context, d->x, input, sizeof d->x, IFN_COPY_H2D, s) ||
        b.copy(b.context, &d->bad, &bad, sizeof bad, IFN_COPY_H2D, s))
        return 1;
    unsigned seed = 49;
    for (unsigned i = 0; i < ifn_matrices; ++i) {
        for (unsigned j = 0; j < ifn_rows * ifn_cols; ++j) {
            seed = 1664525u * seed + 1013904223u;
            h.raw[j] = (uint16_t)((seed & 0x80000000u) >> 16 | (108u << 7) + ((seed >> 8) & 2047u));
            if (j % (39 * 256) == 0)
                h.raw[j] = (j & 256) ? 0x8000 : 0x3f80;
        }
        unsigned words = ifn_pack(h.raw, h.packed);
        auto &f = d->f[i];
        if (b.copy(b.context, f.raw, h.raw, sizeof h.raw, IFN_COPY_H2D, s) ||
            b.copy(b.context, &f.packed, &h.packed, sizeof h.packed.index + words * 4,
                   IFN_COPY_H2D, s))
            return 1;
        ifn_compare_band<<<ifn_groups / 4, 128, 0, s>>>(&f, &d->bad);
        if (cudaGetLastError() != cudaSuccess || ifn_launch_band(d, i, false, s) ||
            ifn_launch_band(d, i, true, s) ||
            b.copy(b.context, h.control, f.control, sizeof h.control, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.trial, f.trial, sizeof h.trial, IFN_COPY_D2H, s) ||
            b.copy(b.context, &bad, &d->bad, sizeof bad, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || bad || std::memcmp(h.control, h.trial, sizeof h.trial))
            return 1;
        std::printf("matched %u raw %zu packed %zu\n", i, sizeof h.raw,
                    sizeof h.packed.index + words * 4);
    }
    for (unsigned arm = 0; arm < 3; ++arm) {
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < 128; ++i)
                if (ifn_launch_band(d, i % ifn_matrices, arm == 1, s))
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
                           *h, input, bad);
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
