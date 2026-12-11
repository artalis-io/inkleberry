/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_SESSION_H
#define IFN_ENGINE_VISION_SESSION_H
#include "ifn_engine.h"
struct ifn_vision_patch_owner;
#include "vision_input.h"
#include "engine_control.h"

#define IFN_VISION_REQUEST_IMAGES 2u

typedef struct {
    const float *pixels;
    size_t rows, cols, count;
    ifn_vision_span span;
} ifn_vision_request_image;

/* Canonical pixels and the prepared encoder are borrowed under the decoder lease.
 * Descriptors are supplied in prompt order with sequential image indices. */
typedef struct {
    struct ifn_vision_patch_owner *encoder;
    size_t image_count;
    ifn_vision_request_image images[IFN_VISION_REQUEST_IMAGES];
} ifn_vision_request;

/* Checked FP32 composition; failed preparation retains a nonnull owner for close
 * retry. Uses the checkpoint's existing immutable mapping, never a second open. */
ifn_status ifn_vision_session_encoder_create(const ifn_inkling_checkpoint *, size_t, int,
                                             const ifn_options *, struct ifn_vision_patch_owner **);
ifn_status ifn_vision_session_encoder_destroy(struct ifn_vision_patch_owner **);
ifn_status ifn_session_generate_image(ifn_session *, const int32_t *, size_t, size_t,
                                      const ifn_decode_options *, const ifn_vision_request *,
                                      int32_t *, size_t, ifn_token_callback, void *,
                                      ifn_decode_stats *, const ifn_run_control *);
/* Explicit RNE BF16 handoff represented as FP32 for the existing decoder.
 * In-place, finite inputs/outputs required; not another embedding normalization. */
ifn_status ifn_vision_bf16_features(float *, size_t);
#endif
