/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_patch.h"
#include "checked_prefill.h"
#include "device_cuda.h"

ifn_vision_patch_backend ifn_vision_patch_cuda_backend(void) {
    ifn_vision_patch_backend backend = {0};
    backend.memory = ifn_cuda_device_backend();
    backend.blas_create = ifn_blas_create;
    backend.blas_destroy = ifn_blas_destroy;
    backend.stage = ifn_vision_patch_stage;
    backend.block_stage = ifn_vision_block_stage;
    backend.projector_stage = ifn_vision_projector_stage;
    return backend;
}

ifn_vision_patch_backend ifn_vision_fp32_cuda_backend(void) {
    ifn_vision_patch_backend backend = ifn_vision_patch_cuda_backend();
    backend.stage = ifn_vision_fp32_patch_stage;
    backend.block_stage = ifn_vision_fp32_block_stage;
    backend.projector_stage = ifn_vision_fp32_projector_stage;
    backend.profile = IFN_VISION_FP32;
    return backend;
}
