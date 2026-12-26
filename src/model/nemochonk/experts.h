/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_EXPERTS_H
#define IFN_NANO_EXPERTS_H
#include "checkpoint.h"

/* Bind the mixer index, not its following E symbol. All views borrow shards. */
typedef struct {
    size_t id;
    ifn_tensor_binding w1, s1, w2, s2;
} ifn_nano_expert;

ifn_status ifn_nano_bind_expert(ifn_safetensors *const *shards, size_t count, size_t layer,
                                size_t id, ifn_nano_expert *out);
#endif
