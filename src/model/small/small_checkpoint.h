/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_CHECKPOINT_H
#define IFN_SMALL_CHECKPOINT_H
#include "ifn_core.h"

typedef struct {
    const char *name;
    uint64_t bytes;
    const char *digest;
    int shard;
} ifn_small_pin;

typedef struct {
    uint64_t mapped, payload, tensors;
} ifn_small_inventory;

const ifn_small_pin *ifn_small_checkpoint_pins(size_t *count);
ifn_status ifn_small_verify_file(const char *root, const ifn_small_pin *pin,
                                 const ifn_options *options, ifn_small_inventory *out);
#endif
