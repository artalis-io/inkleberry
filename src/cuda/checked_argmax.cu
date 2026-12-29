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
