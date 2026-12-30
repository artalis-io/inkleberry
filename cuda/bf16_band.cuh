/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original reversible BF16 storage and octet arithmetic. */
#ifndef IFN_BF16_BAND_CUH
#define IFN_BF16_BAND_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ifn_cuda {
static __device__ unsigned ifn_expand(unsigned n) {
    return ((n & 0x07070707u) + 0x36363636u) | ((n & 0x08080808u) << 4);
}

static __device__ uint4 ifn_read_band(const unsigned *index, const unsigned *payload, unsigned g, unsigned lane) {
    unsigned entry = index[g];
    const unsigned *p = payload + (entry & ~1u);
    if (entry & 1)
        return make_uint4(p[4 * lane], p[4 * lane + 1], p[4 * lane + 2], p[4 * lane + 3]);
    unsigned a = p[lane], c = p[lane + 32], h = p[lane + 64];
    unsigned l = ifn_expand(h), r = ifn_expand(h >> 4);
    return make_uint4(__byte_perm(a, l, 0x5140), __byte_perm(a, l, 0x7362),
                      __byte_perm(c, r, 0x5140), __byte_perm(c, r, 0x7362));
}

template <unsigned ifn_unroll, unsigned ifn_row_groups, bool ifn_write = false>
static __global__ void ifn_band_gemv(const unsigned *index, const unsigned *payload, const float4 *input, float *out, bool round,
                                     const float *rows = nullptr, const float *factors = nullptr,
#ifdef IFN_FINITE_WRITE_CONTROL
                                     unsigned *invalid = nullptr,
#endif
                                     float *dest = nullptr) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc = 0;
#pragma unroll (ifn_unroll)
    for (unsigned j = 0; j < ifn_row_groups; ++j) {
        uint4 v = ifn_read_band(index, payload, row * ifn_row_groups + j, lane);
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
    if constexpr (ifn_write) {
        static_assert(ifn_row_groups == 6);
        float y = __bfloat162float(__float2bfloat16_rn(acc));
        if (!lane)
            out[row] = y;
        y = __shfl_sync(0xffffffffu, y, 0);
        if (lane < 3) {
            unsigned k = lane * 3072 + row;
            float v = __fmaf_rn(factors[2*lane], y + 0.0f, rows[k] * factors[2*lane+1]);
            dest[k] = __bfloat162float(__float2bfloat16_rn(v));
#ifdef IFN_FINITE_WRITE_CONTROL
        if (invalid && !isfinite(dest[k]))
            atomicOr(invalid, 1u);
#endif
        }
    } else if (!lane)
        out[row] = round ? __bfloat162float(__float2bfloat16_rn(acc)) : acc;
}

} // namespace ifn_cuda
#endif
