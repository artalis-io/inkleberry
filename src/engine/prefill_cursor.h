/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_PREFILL_CURSOR_H
#define IFN_PREFILL_CURSOR_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Private resumable position, not a scheduler or public ABI. One invocation has
 * the exact geometry of the released no-prefix AR prompt loop. */
typedef struct {
    size_t total, offset;
    bool complete;
} ifn_prefill_cursor;

typedef struct {
    int32_t tokens;
    bool wide, head;
} ifn_prefill_slice;

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
static inline bool ifn_prefill_next(size_t remaining, ifn_prefill_slice *out) {
    if (!remaining || !out)
        return false;
    if (remaining > 32) {
        size_t available = (remaining - 1) & ~(size_t)7;
        *out = (ifn_prefill_slice){(int32_t)(available > 2048 ? 2048 : available), true, false};
    } else {
        size_t count = remaining > 8 ? 8 : remaining;
        *out = (ifn_prefill_slice){(int32_t)count, false, count == remaining};
    }
    return true;
}
#endif /* modular or CUDA-enabled amalgamation */
#endif
