// SPDX-License-Identifier: Apache-2.0
#include "inkling2_small_cuda_frame.cu"

// Called only by the owning executor after checking the prepared capacity.
extern "C" int ifn_small_frames_length(ifn_small_frames *f, int length) {
    if (!f || length < 2 || length > IFN_SMALL_MAX_PROMPT)
        return cudaErrorInvalidValue;
    f->length = length;
    return cudaSuccess;
}
