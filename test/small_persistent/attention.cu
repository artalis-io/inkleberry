// SPDX-License-Identifier: Apache-2.0
#include "inkling2_small_cuda_attention.cu"

// Only a successfully retired, whole greedy sequence may be reset. The
// kernels gate reads by absolute position and overwrite before first use.
extern "C" __attribute__((visibility("default"))) int
ifn_small_sequence_reset(ifn_small_cuda_sequence *s, int length) {
    if (!s || s->failed || !s->dense || s->dense->failed || s->committed || length <= 0)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(s->gpu));
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(s->stream));
    for (int i = s->first; i < s->end; ++i)
        if (s->next_attention[i] != length || s->next_conv[i][0] != length ||
            s->next_conv[i][1] != length)
            return cudaErrorInvalidValue;
    for (int i = s->first; i < s->end; ++i)
        s->next_attention[i] = s->next_conv[i][0] = s->next_conv[i][1] = 0;
    return cudaSuccess;
}

// Requested payload only, excluding driver allocation granularity.
extern "C" __attribute__((visibility("default"))) size_t
ifn_small_gate_pinned(const ifn_small_dense_bank *bank) {
    return bank && bank->gate_host ? ifn_small_gate_batch * ifn_small_gate_rows * sizeof(float) : 0;
}
