/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ROUTE_STEP_H
#define IFN_NANO_ROUTE_STEP_H
#include <stdbool.h>
#if (defined(IFN_MX4_SUBGROUP_CONTROL) || defined(IFN_MX4_VECTOR_BATCH)) && !defined(__cplusplus)
#include <stdalign.h>
#endif
#include "device_backend.h"
#include "model/nemochonk/text.h"
#include "core/ordered/route_types.h"

/* One reusable device scratch span for serial execution. The caller
 * supplies a normalized device input, an admitted block and writable
 * route status storage. Keep spans alive until synchronized even on error.
 * Only the host route readback synchronizes explicitly. Discard all outputs on
 * error and invalidate the session on device failure. */
typedef struct {
    float logits[512], bias[512];
    ifn_route_work work;
    uint16_t gate[512][3072], down[768][3072];
#if defined(IFN_MX4_SUBGROUP_CONTROL) || defined(IFN_MX4_VECTOR_BATCH)
    /* Both activation vectors and the following weight tile use 128-bit loads. */
    alignas(16) float latent[768];
#else
    float latent[768];
#endif
    float hidden[4096], rows[10 * 768], sum[768];
#ifdef IFN_MX4_GROUP_CONTROL
#if !defined(IFN_NANO_RESIDENT_ROUTE) || defined(IFN_EXPERT_A8_CONTROL)
#error "Grouped projections require resident weights and ordinary activations"
#endif
    /* Reuse the unused upload area in the resident image. */
    union {
        uint8_t weights[4096 * 768 / 2];
        float grouped[10 * 4096];
    };

    uint8_t scales[4096 * 768 / 32];
#else
    uint8_t weights[4096 * 768 / 2], scales[4096 * 768 / 32];
#endif
#ifdef IFN_EXPERT_A8_CONTROL
    float rounded_latent[768];
    uint8_t activation_scales[4096 / 32];
#endif
} ifn_nano_route_scratch;

#ifdef IFN_NANO_RESIDENT_ROUTE
/* Device storage for one admitted routed block. Keep packed checkpoint
 * bytes and group scales disjoint, indexed by the original expert ID. */
typedef struct {
    uint8_t w1[4096 * 384], s1[4096 * 24], w2[768 * 2048], s2[768 * 128];
} ifn_nano_expert_weights;

typedef struct {
    uint16_t gate[512][3072], down[768][3072], up[3072][768], norm[768];
    float bias[512];
    ifn_nano_expert_weights experts[512];
} ifn_nano_route_source;

#define IFN_NANO_ROUTE_SLOTS 28u
#define IFN_NANO_ROUTE_BYTES (IFN_NANO_ROUTE_SLOTS * sizeof(ifn_nano_route_source))

typedef struct {
    const ifn_nano_route_source *block[72];
} ifn_nano_route_bank;

ifn_status ifn_nano_prepare_routes(const ifn_device_backend *, void *, const ifn_nano_text *,
                                   void *, size_t, ifn_nano_route_bank *);
#else
typedef ifn_nano_checkpoint ifn_nano_route_source;
#endif

#ifdef IFN_MX4_INDEXED_CONTROL
#if !defined(IFN_MX4_VECTOR_BATCH) || !defined(IFN_MX4_GROUP_CONTROL) ||                           \
    defined(IFN_EXPERT_GROUP_A8_CONTROL)
#error "Indexed projections require grouped resident vectors and ordinary activations"
#endif
/* In the indexed trial, report failures in the lane's device word.
 * The caller must check it before publishing state or logits. */
typedef unsigned ifn_nano_route_status;
#else
typedef ifn_route_work ifn_nano_route_status;
#endif

ifn_status ifn_nano_route_step(const ifn_device_backend *, void *stream,
                               const ifn_nano_route_source *, const ifn_nano_block *,
                               const float *input, ifn_nano_route_scratch *,
                               ifn_nano_route_status *status, bool (*cancel)(void *),
                               void *context);
#endif
