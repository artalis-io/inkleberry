/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ROUTED_H
#define IFN_NANO_ROUTED_H
#include "model/nemochonk/experts.h"

typedef struct {
    float scores[512], ranks[512], weights[10], hidden[4096], individual[10][768], sum[768];
    size_t chosen[10];
} ifn_nano_routed;

/* Inputs are the 512 gate logits, validated F32 correction bytes and the
 * down-projected latent activation. Caller owns scratch. Discard on failure. */
ifn_status ifn_nano_route(const float logits[512], const uint8_t bias[2048], ifn_nano_routed *work);
/* Supply the ten validated expert bindings in route order. */
ifn_status ifn_nano_reduce(const ifn_nano_expert experts[10], const float latent[768],
                           ifn_nano_routed *work);
/* Connected BF16 profile. Keep the unrounded control above independent. */
ifn_status ifn_nano_reduce_bf16(const ifn_nano_expert experts[10], const float latent[768],
                                ifn_nano_routed *work);
#endif
