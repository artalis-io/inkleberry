/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_VISION_GEOMETRY_H
#define IFN_VISION_GEOMETRY_H
#include "internal.h"

/* One projected row per image cell. This describes storage only. It cannot
 * select a CUDA kernel, change the backbone, or authorize a checkpoint. */
typedef struct {
    size_t width;
} ifn_vision_geometry;

static inline bool ifn_vision_feature_bytes(ifn_vision_geometry geometry, size_t cells,
                                            size_t element_bytes, size_t *out) {
    size_t elements;
    return geometry.width && cells && element_bytes && out &&
           ifn_size_mul(cells, geometry.width, &elements) &&
           ifn_size_mul(elements, element_bytes, out);
}
#endif
