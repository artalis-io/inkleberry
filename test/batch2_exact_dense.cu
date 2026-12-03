/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification-only dispatch of an EXISTING template. No device body changes.
 * Link before the GPU archive, replacing its GEMV object in this executable only. */
#include "../cuda/kernels_gemv.cu"
#include "../src/cuda_abi.h"

extern "C" int ifn_batch2_exact_linear(const ifn_cuda_c_linear_weight *w, const void *input,
                                       float *output, void *raw_stream) {
    if (!w || w->kind != 2 || !input || !output || w->rows <= 0 || w->cols <= 0 || w->cols % 16)
        return (int)cudaErrorInvalidValue;
    ifn_cuda::ifn_cuda_linear_nvfp4_h_kernel<2, false, 16>
        <<<(w->rows + 7) / 8, 128, 0, static_cast<cudaStream_t>(raw_stream)>>>(
            static_cast<const uint8_t *>(w->data), w->scales, w->global_scale,
            static_cast<const __half *>(input), output, w->rows, w->cols);
    return (int)cudaPeekAtLastError();
}
