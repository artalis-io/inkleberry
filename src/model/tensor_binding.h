/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TENSOR_BINDING_H
#define IFN_TENSOR_BINDING_H
#include "ifn_core.h"

/* A binding borrows its descriptor and payload from shards[shard]. Keep the
 * mapping immutable and open through the last consumer. The caller selects
 * the namespace (one file for a fixed source, all shards for a split file).
 * A required role must have exactly one owner in that namespace. Names are
 * terminated strings. Shape supplies rank dimensions, or NULL for a scalar.
 * Failure clears the binding. No storage is allocated or retained. */
typedef struct {
    const ifn_tensor_info *info;
    const uint8_t *data;
    size_t shard;
} ifn_tensor_binding;

ifn_status ifn_tensor_match(const ifn_tensor_info *, const char *name, ifn_dtype, uint32_t rank,
                            const uint64_t *shape);
ifn_status ifn_tensor_bind(ifn_safetensors *const *shards, size_t count, const char *name,
                           ifn_dtype, uint32_t rank, const uint64_t *shape,
                           ifn_tensor_binding *out);
/* Private admission for immutable, ordered shards up to 32768 entries.
 * Same borrowed lifetime as open_memory. Requires contiguous header order. */
ifn_status ifn_safetensors_open_ordered(const void *, size_t, const ifn_options *,
                                        ifn_safetensors **);
#endif
