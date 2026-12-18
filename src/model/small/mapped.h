/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_MAPPED_H
#define IFN_SMALL_MAPPED_H
#include "ifn_core.h"

typedef struct {
    const uint8_t *part[4];
    size_t bytes[4];
    float scale[2];
} ifn_small_source;

typedef struct {
    ifn_safetensors *shard[24];
    const uint8_t *layer[48][24];
    const uint8_t *embed, *norm, *query, *final, *head;
    ifn_small_source expert[48][384];
} ifn_small_mapped;

/* Exclusive loader. Keep backing files immutable until all workers are joined. */
ifn_status ifn_small_map(ifn_small_mapped *, const char *, const ifn_options *);
void ifn_small_unmap(ifn_small_mapped *);
#endif
