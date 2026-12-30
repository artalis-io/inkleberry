/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Checked stream adapters for reversible BF16 matrices. */
#include "../engine/ordered/bf16_band.h"
#include "../../cuda/bf16_band_pack.cuh"
#include <limits.h>

extern "C" int ifn_checked_band_append(const uint16_t *src, unsigned groups, unsigned first,
                                       unsigned *index, unsigned entries, unsigned *words,
                                       unsigned capacity, unsigned *invalid, void *stream) {
    if (!src || !groups || !index || !words || !capacity || !invalid || !stream ||
        entries > UINT_MAX / 256 || first >= entries || groups > entries - first ||
        (uintptr_t)src % 2 || ((uintptr_t)index | (uintptr_t)words | (uintptr_t)invalid) % 4)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    unsigned grid = (groups + 3) / 4;
    ifn_cuda::ifn_band_mark<<<grid, 128, 0, s>>>(src, groups, index + first);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_band_offsets<<<1, 32, 0, s>>>(index, first, groups, capacity, invalid);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_band_store<<<grid, 128, 0, s>>>(src, groups, index + first, words, invalid);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_band_verify<<<grid, 128, 0, s>>>(src, groups, index + first, words, capacity,
                                                  invalid);
    return cudaGetLastError();
}

template <unsigned ifn_cols = 3072>
static int ifn_band_linear(const unsigned *index, unsigned entries, const unsigned *words,
                           const float *input, float *out, unsigned rows, void *stream,
                           bool round) {
    static_assert(ifn_cols == 3072 || ifn_cols == 1536);
    constexpr unsigned groups = ifn_cols / 256;
    if (!index || !words || !input || !out || !stream || !rows || rows % 4 ||
        rows > UINT_MAX / ifn_cols || rows * groups != entries || (uintptr_t)input % alignof(float4) ||
        ((uintptr_t)index | (uintptr_t)words | (uintptr_t)out) % 4)
        return cudaErrorInvalidValue;
#if defined(IFN_BAND_SHAPE_CONTROL)
    // The 3072-column trial retained full unrolling only at 18528 rows.
    const bool full = rows == 18528;
#elif defined(IFN_BAND_UNROLL_CONTROL)
    constexpr bool full = true;
#else
    constexpr bool full = false;
#endif
    if (ifn_cols == 1536 || full)
        ifn_cuda::ifn_band_gemv<groups, groups><<<rows / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            index, words, reinterpret_cast<const float4 *>(input), out, round);
    else
        ifn_cuda::ifn_band_gemv<4, groups><<<rows / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            index, words, reinterpret_cast<const float4 *>(input), out, round);
    return cudaGetLastError();
}

extern "C" int ifn_checked_band_project(const unsigned *index, unsigned entries,
                                        const unsigned *words, const float *input, float *out,
                                        unsigned rows, void *stream) {
    return ifn_band_linear(index, entries, words, input, out, rows, stream, true);
}

extern "C" int ifn_checked_band_logits(const unsigned *index, unsigned entries,
                                        const unsigned *words, const float *input, float *out,
                                        unsigned rows, void *stream) {
    return ifn_band_linear(index, entries, words, input, out, rows, stream, false);
}

#ifdef IFN_BAND_1536_CONTROL
extern "C" int ifn_checked_band_project_1536(const unsigned *index, unsigned entries,
                                             const unsigned *words, const float *input, float *out,
                                             unsigned rows, void *stream) {
    return ifn_band_linear<1536>(index, entries, words, input, out, rows, stream, true);
}
#endif

#ifdef IFN_BAND_WRITE_CONTROL
extern "C" int ifn_checked_band_write(const unsigned *index, unsigned entries, const unsigned *words,
                           const float *input, float *update, const float *rows,
                           const float *factors, float *dest,
#ifdef IFN_FINITE_WRITE_CONTROL
                           unsigned *invalid,
#endif
                           void *stream) {
#ifdef IFN_FINITE_WRITE_CONTROL
    if ((uintptr_t)invalid % alignof(unsigned))
        return cudaErrorInvalidValue;
#endif
    if (!index || !words || !input || !update || !rows || !factors || !dest || !stream ||
        entries != 3072 * 6 || (uintptr_t)input % alignof(float4) ||
        ((uintptr_t)index | (uintptr_t)words | (uintptr_t)update | (uintptr_t)rows |
         (uintptr_t)factors | (uintptr_t)dest) % 4)
        return cudaErrorInvalidValue;
    const auto overlap = [](const float *a, unsigned n, const float *b, unsigned m) {
        uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
        return x <= y ? y - x < n * sizeof(float) : x - y < m * sizeof(float);
    };
    if ((rows != dest && overlap(rows, 9216, dest, 9216)) ||
        overlap(update, 3072, dest, 9216) || overlap(update, 3072, rows, 9216) ||
        overlap(update, 3072, factors, 6) || overlap(dest, 9216, factors, 6) ||
        overlap(update, 3072, input, 1536) || overlap(dest, 9216, input, 1536))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_band_gemv<6, 6, true><<<768, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        index, words, reinterpret_cast<const float4 *>(input), update, true, rows, factors,
#ifdef IFN_FINITE_WRITE_CONTROL
        invalid,
#endif
        dest);
    return cudaGetLastError();
}
#endif
