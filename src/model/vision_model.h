/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_VISION_MODEL_H
#define IFN_VISION_MODEL_H
#include "inkling.h"
#include "vision_geometry.h"

/* Private Inkling vision backbone with explicit output geometry. No automatic loading, upload or
 * enablement. */
#define IFN_VISION_TENSORS 422u
#define IFN_VISION_LAYERS 23u
#define IFN_VISION_HIDDEN 1024u
#define IFN_VISION_HEADS 16u
#define IFN_VISION_MLP 4096u

typedef struct {
    /* Borrowed metadata; the immutable mapping must outlive this view. */
    const ifn_tensor_info *tensors[IFN_VISION_TENSORS];
    size_t bytes;
} ifn_vision_weights;

ifn_status ifn_vision_visit_specs(ifn_vision_geometry geometry, ifn_spec_fn, void *);
/* Requires every known visual role, with no additional visual roles. Unrelated
 * text/MTP roles are ignored. On failure out is unchanged. No allocation. */
ifn_status ifn_vision_bind_weights(ifn_vision_geometry geometry, const ifn_safetensors *,
                                   ifn_vision_weights *);

/* Named BF16/FP32 buffers for the first query-tiled encoder baseline. All sizes
 * are checked; separate buffers avoid unproved lifetime aliasing. Not a complete
 * session estimate: excludes weights, decoder, input copies and unknown vendor
 * workspaces. No shipping token cap or latency guarantee follows from this. */
typedef struct {
    size_t positions, query_rows;
    size_t hidden_bytes, qkv_bytes, mlp_bytes, score_bytes;
    size_t merged_bytes, projector_bytes, feature_bytes, total_bytes;
} ifn_vision_workspace;

ifn_status ifn_vision_plan_workspace(ifn_vision_geometry geometry, size_t image_tokens,
                                     size_t query_rows, ifn_vision_workspace *);
/* FP32 named-buffer reservation, up to IFN_INFER_VISION_MAX_CELLS, fixed query tile 64.
 * Host includes 64 KiB bookkeeping allowance; vendor workspace remains unknown. */
ifn_status ifn_vision_plan_encoder(ifn_vision_geometry geometry, size_t, size_t *, size_t *);
#endif
