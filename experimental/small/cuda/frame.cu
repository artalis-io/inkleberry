// SPDX-License-Identifier: Apache-2.0
#include "inkling2_small_cuda_frame.cu"

// Called only by the owning executor after checking the prepared capacity.
extern "C" int ifn_small_frames_length(ifn_small_frames *f, int length) {
    if (!f || length < 2 || length > IFN_SMALL_MAX_PROMPT)
        return cudaErrorInvalidValue;
    f->length = length;
    return cudaSuccess;
}

// Export an additional terminal row after the resident forward. The existing
// unpack path already exports the last row of the combined prompt.
extern "C" int ifn_small_frames_endpoint(ifn_small_frames *f, int row, ifn_small_frame *out) {
    if (!f || !out || row < 0 || row >= f->length)
        return cudaErrorInvalidValue;
    IFN_FRAME_TRY(cudaSetDevice(1));
    for (int d = 0; d < ifn_depth; ++d) {
        const float *source = f->base[1] + size_t(d) * ifn_width * f->length + row;
        float *target = d == ifn_depth - 1 ? out->hidden : out->normalized_blocks[d];
        IFN_FRAME_TRY(cudaMemcpy2D(target, sizeof(float), source, f->length * sizeof(float),
                                   sizeof(float), ifn_width, cudaMemcpyDeviceToHost));
    }
    return cudaSuccess;
}
