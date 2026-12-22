/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_EXPERT_STORAGE_H
#define IFN_EXPERT_STORAGE_H
#include "internal.h"
#include "quant_blocks.h"

/* Physical checkpoint representation only. The model selects the encoding,
 * logical dimensions and role names. Conversion for execution is separate. */
typedef enum { IFN_STORAGE_NVFP4, IFN_STORAGE_MXFP8 } ifn_expert_encoding;

typedef struct {
    ifn_dtype dtype;
    size_t columns, stride, bytes;
} ifn_expert_plane;

typedef struct {
    ifn_expert_plane weights, scales;
    size_t amax_bytes, denominator_bytes;
} ifn_expert_storage;

static inline ifn_status ifn_expert_storage_plan(ifn_expert_encoding format, size_t experts,
                                                 size_t rows, size_t columns,
                                                 ifn_expert_storage *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_expert_storage){0};
    if (!experts || !rows || !columns ||
        (format != IFN_STORAGE_NVFP4 && format != IFN_STORAGE_MXFP8))
        return IFN_INVALID_ARGUMENT;
    bool nv = format == IFN_STORAGE_NVFP4;
    size_t block = nv ? IFN_NVFP4_BLOCK_VALUES : IFN_MXFP8_BLOCK_VALUES;
    if (columns % block)
        return IFN_FORMAT;
    ifn_expert_storage p = {0};
    p.weights.dtype = nv ? IFN_U8 : IFN_F8_E4M3;
    p.weights.columns = nv ? columns / IFN_NVFP4_VALUES_PER_BYTE : columns;
    p.scales.dtype = nv ? IFN_F8_E4M3 : IFN_U8;
    p.scales.columns = columns / block;
    if (!ifn_size_mul(rows, p.weights.columns, &p.weights.stride) ||
        !ifn_size_mul(rows, p.scales.columns, &p.scales.stride) ||
        !ifn_size_mul(experts, p.weights.stride, &p.weights.bytes) ||
        !ifn_size_mul(experts, p.scales.stride, &p.scales.bytes) ||
        (nv && !ifn_size_mul(experts, 4, &p.amax_bytes)))
        return IFN_LIMIT;
    p.denominator_bytes = nv ? 4 : 0;
    *out = p;
    return IFN_OK;
}
#endif
