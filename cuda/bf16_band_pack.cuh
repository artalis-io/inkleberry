/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original BF16 exponent packing. Preparation only. */
#ifndef IFN_BF16_BAND_PACK_CUH
#define IFN_BF16_BAND_PACK_CUH
#include "bf16_band.cuh"

namespace ifn_cuda {
// One warp per group. Keep raw bits for every exception, including signed zero.
static __global__ void ifn_band_mark(const uint16_t *src, unsigned n, unsigned *index) {
    unsigned g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= n)
        return;
    unsigned lane = threadIdx.x % 32;
    bool raw = false;
    for (unsigned j = 0; j < 256; j += 32)
        raw |= ((src[g * 256 + j + lane] >> 7) & 255u) - 108u >= 16;
    unsigned flag = __any_sync(0xffffffffu, raw);
    if (!lane)
        index[g] = flag;
}

// Single warp. Offsets include earlier appends. Validate the entire suffix
// before allowing any stores to the payload, including on capacity failure.
static __global__ void ifn_band_offsets(unsigned *index, unsigned first, unsigned n,
                                        unsigned capacity, unsigned *invalid) {
    unsigned lane = threadIdx.x;
    unsigned prev = first ? index[first - 1] : 0;
    unsigned cursor = first ? (prev & ~1u) + 96 + 32 * (prev & 1u) : 0;
    for (unsigned base = 0; base < n; base += 32) {
        unsigned i = base + lane;
        unsigned raw = i < n ? index[first + i] : 0;
        unsigned bits = __ballot_sync(0xffffffffu, raw);
        unsigned prior = __popc(bits & ((1u << lane) - 1));
        if (i < n)
            index[first + i] = (cursor + 96 * lane + 32 * prior) | raw;
        cursor += 96 * min(32u, n - base) + 32 * __popc(bits);
    }
    if (!lane)
        *invalid = cursor > capacity;
}

static __global__ void ifn_band_store(const uint16_t *src, unsigned n, const unsigned *index,
                                      unsigned *payload, const unsigned *invalid) {
    unsigned g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= n || *invalid)
        return;
    unsigned lane = threadIdx.x % 32, entry = index[g];
    unsigned *p = payload + (entry & ~1u);
    src += g * 256 + lane * 8;
    unsigned high = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned a = src[2 * j], b = src[2 * j + 1];
        if (entry & 1) {
            p[lane * 4 + j] = a | (b << 16);
        } else {
            // Nibbles for the second half share bytes with the first half.
            unsigned shift = 16 * (j % 2) + 4 * (j / 2);
            high |= (((a >> 8) - 54) & 7u | ((a >> 12) & 8u)) << shift;
            high |= (((b >> 8) - 54) & 7u | ((b >> 12) & 8u)) << (shift + 8);
        }
    }
    if (!(entry & 1)) {
        for (unsigned k = 0; k < 2; ++k) {
            unsigned low = 0;
            for (unsigned j = 0; j < 4; ++j)
                low |= (src[k * 4 + j] & 255u) << (j * 8);
            p[lane + 32 * k] = low;
        }
        p[lane + 64] = high;
    }
}

static __global__ void ifn_band_verify(const uint16_t *src, unsigned n, const unsigned *index,
                                       const unsigned *payload, unsigned capacity, unsigned *invalid) {
    unsigned g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= n)
        return;
    unsigned lane = threadIdx.x % 32, entry = index[n - 1];
    unsigned size = (entry & 1) ? 128 : 96;
    if (size > capacity || (entry & ~1u) > capacity - size)
        return;
    uint4 v = ifn_read_band(index, payload, g, lane);
    unsigned words[] = {v.x, v.y, v.z, v.w};
    for (unsigned j = 0; j < 8; ++j)
        if ((uint16_t)(words[j / 2] >> (16 * (j % 2))) != src[g * 256 + lane * 8 + j])
            atomicOr(invalid, 1u);
}
} // namespace ifn_cuda
#endif
