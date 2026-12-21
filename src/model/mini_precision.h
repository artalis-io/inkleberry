/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_MINI_PRECISION_H
#define IFN_MINI_PRECISION_H
#include "ifn_weights.h"
#include "mini_quant.h"

/* Existing representation IDs are also the CUDA weight-kind IDs.
 * Exact retains the checkpoint's mixed expert formats, not full precision. */
static inline unsigned ifn_inkling_expert_precision(ifn_weight_mode mode, unsigned layer) {
    return IFN_MINI_NVFP4_LAYER(layer) || mode == IFN_WEIGHT_NVFP4 ? IFN_WEIGHT_NVFP4
                                                                   : IFN_WEIGHT_FP8;
}

static inline unsigned ifn_inkling_mtp_precision(ifn_weight_mode mode, uint32_t force_bf16) {
    return mode == IFN_WEIGHT_EXACT || force_bf16 ? IFN_WEIGHT_EXACT : IFN_WEIGHT_NVFP4;
}
#endif
