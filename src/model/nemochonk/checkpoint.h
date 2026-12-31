/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_CHECKPOINT_H
#define IFN_NANO_CHECKPOINT_H
#include "file_map.h"
#include "tensor_binding.h"

typedef struct {
    const char *repository, *revision, *pattern;
    size_t context, gdp_bytes, conv_bytes, kv_bytes, index_bytes, selection_bytes;
    /* Structural plan from build pins. Loading still authenticates each file. */
    uint64_t mapped_bytes;
    const char *tokenizer_digest;
} ifn_nano_config;

typedef struct {
    ifn_nano_config config;
    ifn_file_map maps[4];
    ifn_safetensors *shards[4];
} ifn_nano_checkpoint;

/* Conservative single-lane text reference sizes in FP32. Selection scratch
 * accounts for one current query only. No GPU capacity claims. */
ifn_status ifn_nano_configure(size_t context, size_t batch, ifn_nano_config *out);
/* Fresh caller storage. Keep files immutable and callbacks live through close.
 * Single owner. Bindings borrow the checkpoint. Failure leaves an empty owner. */
ifn_status ifn_nano_open(const char *root, size_t context, const ifn_options *options,
                         ifn_nano_checkpoint *out);
void ifn_nano_close(ifn_nano_checkpoint *owner);
/* Verified vocabulary only. Caller supplies resolved options and closes the map. */
ifn_status ifn_nano_map_tekken(const char *, const ifn_options *, ifn_file_map *);
#endif
