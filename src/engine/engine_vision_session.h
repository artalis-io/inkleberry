/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_SESSION_H
#define IFN_ENGINE_VISION_SESSION_H
#include "engine_vision_encoder.h"
#include "vision_input.h"
#include "engine_control.h"

/* Private V2 single-image request. Canonical pixels and prepared FP32 encoder
 * are exclusively borrowed until return. The decoder execution lease also
 * covers encoding. No provider/HTTP, graphs, speculation or prefix reuse yet. */
typedef struct {
    ifn_vision_patch_owner *encoder;
    const float *pixels;
    size_t rows, cols, count;
    ifn_vision_span span;
} ifn_vision_request;

ifn_status ifn_session_generate_image(ifn_session *, const int32_t *, size_t, size_t,
                                      const ifn_decode_options *, const ifn_vision_request *,
                                      int32_t *, size_t, ifn_token_callback, void *,
                                      ifn_decode_stats *, const ifn_run_control *);
/* Explicit RNE BF16 handoff represented as FP32 for the existing decoder.
 * In-place, finite inputs/outputs required; not another embedding normalization. */
ifn_status ifn_vision_bf16_features(float *, size_t);
#endif
