/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_VISION_INPUT_H
#define IFN_INFER_VISION_INPUT_H
#include "infer_handles.h"
#include "ifn_infer_vision.h"
#include "vision_input.h"
#include "vision_geometry.h"

/* Borrowed under the provider's session gate. The provider has already
 * checked the input and request headers and its own decoding options. */
typedef struct {
    ifn_vision_geometry geometry;
    size_t max_images, max_cells, context_tokens;
    uint32_t vocabulary;
    bool enabled;
} ifn_infer_vision_policy;

/* Plan reads descriptors only. Attach publishes canonical pixels through
 * request input_storage on success. Its image views borrow that allocation.
 * If storage_bytes is nonnull, reserve the measured host total and return
 * the complete extent. The tail after the pixels is available for staging.
 * A text-only request returns count zero after checking reserved tokens. */
ifn_status ifn_infer_vision_measure(const ifn_infer_vision_policy *, const ifn_infer_input_v1 *,
                                    const ifn_infer_request_config_v1 *,
                                    ifn_infer_vision_plan_v1 *);
ifn_status ifn_infer_vision_attach(const ifn_infer_vision_policy *, ifn_infer_request *,
                                   const ifn_infer_input_v1 *, const ifn_infer_request_config_v1 *,
                                   ifn_vision_request_image[IFN_VISION_REQUEST_IMAGES], size_t *,
                                   size_t *storage_bytes);
#endif
