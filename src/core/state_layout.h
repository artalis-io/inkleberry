/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_STATE_LAYOUT_H
#define IFN_STATE_LAYOUT_H
#include "internal.h"

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
/* A cursor describes one contiguous allocation. Start at zero, with a fixed
 * power-of-two alignment and a byte limit (SIZE_MAX for measurement).
 * Regions report payload bytes only. The cursor includes trailing padding.
 * Separate cursors can measure private history and temporary workspace. */
typedef struct {
    size_t alignment, limit, bytes, regions;
} ifn_state_layout;

typedef struct {
    size_t offset, bytes;
} ifn_state_region;

/* No storage is touched. On failure neither output changes. */
static inline bool ifn_state_append(ifn_state_layout *layout, size_t count, size_t width,
                                    ifn_state_region *region) {
    size_t bytes, padded, end;
    if (!layout || !region || !count || !width || layout->regions == SIZE_MAX ||
        !ifn_size_mul(count, width, &bytes) || !ifn_size_align(bytes, layout->alignment, &padded) ||
        !ifn_size_add(layout->bytes, padded, &end) || end > layout->limit)
        return false;
    *region = (ifn_state_region){layout->bytes, bytes};
    layout->bytes = end;
    ++layout->regions;
    return true;
}
#endif
#endif
