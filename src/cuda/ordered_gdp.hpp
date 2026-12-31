/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. No retained bridge modifications. */
#ifndef IFN_CHECKED_ORDERED_GDP_HPP
#define IFN_CHECKED_ORDERED_GDP_HPP
#include "../../cuda/ordered_gdp.cuh"

namespace ifn_cuda {
/* All operands are disjoint borrowed device buffers. Current is zero at
 * reset. Synchronize and verify finite results before committing next. */
static inline cudaError_t ifn_ordered_gdp(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                                          const ifn_gdp_state *current, ifn_gdp_state *next,
                                          ifn_gdp_result *result,
#ifdef IFN_FINITE_WRITE_CONTROL
                                          unsigned *invalid,
#endif
#ifdef IFN_GDP_FUSE_CONTROL
                                          float *capture,
#endif
                                          void *stream) {
    if (!w || !x || !current || !next || !result || !stream || next == current)
        return cudaErrorInvalidValue;
#ifdef IFN_FINITE_WRITE_CONTROL
    if (!invalid || (uintptr_t)invalid % alignof(unsigned))
        return cudaErrorInvalidValue;
#endif
    auto s = static_cast<cudaStream_t>(stream);
#ifdef IFN_GDP_FUSE_CONTROL
    ifn_gdp_update<<<24, 256, 0, s>>>(w, x, current, next, invalid, capture, result);
#else
    ifn_gdp_convolve<<<132, 128, 0, s>>>(w, x, current, next,
#ifdef IFN_FINITE_WRITE_CONTROL
    invalid,
#endif
    result);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_gdp_update<<<24, 64, 0, s>>>(w, x, current, next,
#ifdef IFN_FINITE_WRITE_CONTROL
    invalid,
#endif
    result);
#endif
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
