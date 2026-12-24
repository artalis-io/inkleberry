/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_VISION_FEATURES_H
#define IFN_VISION_FEATURES_H
#include "vision_geometry.h"
#include "vision_input.h"

/* Explicit RNE BF16 handoff represented as FP32 for the existing decoder.
 * In-place, finite inputs/outputs required; not another embedding normalization. */
ifn_status ifn_vision_bf16_features(float *, size_t);

/* One owner under the caller's execution lease. Encode synchronously fills
 * exactly the supplied FP32 rows, including any model-specific rounding.
 * The sink may retain a source until its stream drains, even on failure. */
struct ifn_vision_attachment;
typedef ifn_status (*ifn_vision_encode_fn)(void *, const ifn_vision_request_image *, float *,
                                           size_t bytes);
typedef ifn_status (*ifn_vision_copy_fn)(void *, size_t block_element, const float *, size_t bytes);

ifn_status ifn_vision_features_create(ifn_vision_geometry, const ifn_vision_request_image *, size_t,
                                      const ifn_options *, ifn_vision_encode_fn, void *,
                                      struct ifn_vision_attachment **);
ifn_status ifn_vision_features_apply(struct ifn_vision_attachment *, ifn_vision_geometry,
                                     size_t first, size_t rows, ifn_vision_copy_fn, void *);
bool ifn_vision_features_complete(const struct ifn_vision_attachment *);
bool ifn_vision_features_pending(const struct ifn_vision_attachment *);
/* After pending writes have drained, free the single allocation with the
 * same allocator passed to create. No borrowed pixel or callback state remains. */
#endif
