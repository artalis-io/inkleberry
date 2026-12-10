/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_internal.h"
#include "engine_vision_session.h"

ifn_status ifn_vision_session_encoder_create(const ifn_inkling_checkpoint *checkpoint,
                                             size_t tokens, int device, const ifn_options *a,
                                             ifn_vision_patch_owner **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    const ifn_safetensors *file = ifn_inkling_main_file(checkpoint);
    if (!file)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_patch_backend backend = ifn_vision_fp32_cuda_backend();
    ifn_status rc =
        ifn_vision_patch_create_profile(tokens, device, a, &backend, IFN_VISION_FP32, out);
    if (!rc)
        rc = ifn_vision_patch_prepare(*out, file);
    if (!rc)
        rc = ifn_vision_encoder_prepare(*out, file, 64);
    return rc;
}

ifn_status ifn_vision_session_encoder_destroy(ifn_vision_patch_owner **owner) {
    return ifn_vision_patch_destroy(owner);
}
