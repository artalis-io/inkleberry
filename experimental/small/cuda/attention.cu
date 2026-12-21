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

// A cancelled forward stops before layer split. Earlier layers must have
// completed exactly one more window. Never clear a failed or skewed lane.
extern "C" __attribute__((visibility("default"))) int
ifn_small_sequence_abort(ifn_small_cuda_sequence *s, int start, int count, int split) {
    if (!s || s->failed || !s->dense || s->dense->failed || s->committed || start < 0 ||
        count <= 0 || count > s->capacity - start || split < 0 || split >= 48)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(s->gpu));
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(s->stream));
    for (int i = s->first; i < s->end; ++i) {
        const int expected = start + (i < split ? count : 0);
        if (s->next_attention[i] != expected || s->next_conv[i][0] != expected ||
            s->next_conv[i][1] != expected)
            return cudaErrorInvalidValue;
    }
    for (int i = s->first; i < s->end; ++i)
        s->next_attention[i] = s->next_conv[i][0] = s->next_conv[i][1] = 0;
    return cudaSuccess;
}

// Two independent cursors use the same packed, resident gate projection
// as two verifier rows. The last flag requests peer gate execution only.
// The explicit peer selects separate KV, convolution state and positions.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_pair_resident(ifn_small_cuda_sequence *first,
                                        ifn_small_cuda_sequence *second,
                                        const uint8_t *const *weights,
                                        const float *const *inputs, int layer,
                                        int position, int other, float *output) {
    static_assert(ifn_small_gate_batch >= 2 && ifn_small_pack_gate);
    if (!second)
        return cudaErrorInvalidValue;
    return ifn_small_attention_run(first, weights, inputs, layer, position, output, 2,
                                   second, other, false, true);
}
