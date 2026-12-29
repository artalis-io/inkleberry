/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../engine/ordered/argmax.h"
#include "../../cuda/ordered_argmax.cuh"
#include <limits.h>

extern "C" int ifn_checked_argmax(const float *values, unsigned count, unsigned *index,
                                   void *stream) {
    if (!values || !count || count > INT_MAX || !index || !stream)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_argmax_row<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(values, count, index);
    return cudaGetLastError();
}

extern "C" int ifn_checked_argmax_split(const float *values, unsigned count, unsigned *index,
                                         unsigned *scratch, unsigned capacity, void *stream) {
    if (!values || !count || count > INT_MAX || !index || !scratch || !stream || index == scratch)
        return cudaErrorInvalidValue;
    constexpr unsigned threads = 256;
    const unsigned needed = (count + threads - 1) / threads;
    const unsigned blocks = needed < threads ? needed : threads;
    if (capacity < blocks)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    ifn_cuda::ifn_argmax_parts<<<blocks, threads, 0, s>>>(values, count, scratch);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_argmax_finish<<<1, threads, 0, s>>>(values, count, scratch, blocks, index);
    return cudaGetLastError();
}
